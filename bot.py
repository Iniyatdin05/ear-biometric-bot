import io
import os
import cv2
import joblib
import numpy as np
import telebot
from google.oauth2.credentials import Credentials as OAuthCredentials
from googleapiclient.discovery import build
from googleapiclient.http import MediaFileUpload, MediaIoBaseDownload
from telebot import types
import tensorflow as tf

BOT_TOKEN = os.environ.get("BOT_TOKEN")
DRIVE_FOLDER_ID = os.environ.get("DRIVE_FOLDER_ID")
ARCHIVE_FOLDER_ID = (
    os.environ.get("ARCHIVE_FOLDER_ID") or "1TSqW_yZGVgwLtDhh6Olj5-dQwiuwaZZU"
)

GOOGLE_OAUTH_CLIENT_ID = os.environ.get("GOOGLE_OAUTH_CLIENT_ID", "").strip()
GOOGLE_OAUTH_CLIENT_SECRET = os.environ.get(
    "GOOGLE_OAUTH_CLIENT_SECRET", ""
).strip()
GOOGLE_OAUTH_REFRESH_TOKEN = os.environ.get(
    "GOOGLE_OAUTH_REFRESH_TOKEN", ""
).strip()

if not BOT_TOKEN:
    raise ValueError("BOT_TOKEN muhit o'zgaruvchisi topilmadi!")

bot = telebot.TeleBot(BOT_TOKEN)
DATA_DIR = "data"
os.makedirs(DATA_DIR, exist_ok=True)

MODEL_PATH = os.path.join(DATA_DIR, "ear_biometric_model.h5")
ENCODER_PATH = os.path.join(DATA_DIR, "label_encoder.pkl")
META_PATH = os.path.join(DATA_DIR, "Meta (1).xlsx")

BTN_RECOGNIZE = "🔍 Qulaqtı anıqlaw"
BTN_ADD = "➕ Jańa qulaq qosıw"
BTN_CANCEL = "❌ Biykar qılıw"

ANGLES = [
    ("full_face", "Tolıq beti (aldı tárepten) súwret (full_face)"),
    ("left_close", "Shep qulaq jaqın plan súwret (left_close)"),
    ("left_medium", "Shep qulaq orta plan súwret (left_medium)"),
    ("left_wide", "Shep qulaq keń (tolıq) plan súwret (left_wide)"),
    ("right_close", "Oń qulaq jaqın plan súwret (right_close)"),
    ("right_medium", "Oń qulaq orta plan súwret (right_medium)"),
    ("right_wide", "Oń qulaq keń (tolıq) plan súwret (right_wide)"),
]
TOTAL_ANGLES = len(ANGLES)


def main_menu_keyboard():
    markup = types.ReplyKeyboardMarkup(row_width=2, resize_keyboard=True)
    btn1 = types.KeyboardButton(BTN_RECOGNIZE)
    btn2 = types.KeyboardButton(BTN_ADD)
    markup.add(btn1, btn2)
    return markup


def cancel_keyboard():
    markup = types.ReplyKeyboardMarkup(row_width=1, resize_keyboard=True)
    markup.add(types.KeyboardButton(BTN_CANCEL))
    return markup


def get_drive_service():
    """OAuth 2.0 refresh_token orqali shaxsiy Google Drive xizmatini qaytaradi."""
    if (
        GOOGLE_OAUTH_CLIENT_ID
        and GOOGLE_OAUTH_CLIENT_SECRET
        and GOOGLE_OAUTH_REFRESH_TOKEN
    ):
        creds = OAuthCredentials(
            token=None,
            refresh_token=GOOGLE_OAUTH_REFRESH_TOKEN,
            token_uri="https://oauth2.googleapis.com/token",
            client_id=GOOGLE_OAUTH_CLIENT_ID,
            client_secret=GOOGLE_OAUTH_CLIENT_SECRET,
            scopes=["https://www.googleapis.com/auth/drive"],
        )
        return build("drive", "v3", credentials=creds)

    print(
        "OAuth o'zgaruvchilari (GOOGLE_OAUTH_CLIENT_ID, "
        "GOOGLE_OAUTH_CLIENT_SECRET, GOOGLE_OAUTH_REFRESH_TOKEN) o'rnatilmagan!"
    )
    return None


def download_file_from_drive(filename, target_path):
    try:
        service = get_drive_service()
        if not service or not DRIVE_FOLDER_ID:
            return False

        query = f"'{DRIVE_FOLDER_ID}' in parents and name='{filename}' and trashed=false"
        results = (
            service.files()
            .list(
                q=query,
                fields="files(id, name)",
                supportsAllDrives=True,
                includeItemsFromAllDrives=True,
            )
            .execute()
        )
        files = results.get("files", [])

        if not files:
            print(f"{filename} fayli Google Drive'da topilmadi.")
            return False

        file_id = files[0]["id"]
        request = service.files().get_media(fileId=file_id)
        with io.FileIO(target_path, "wb") as fh:
            downloader = MediaIoBaseDownload(fh, request)
            done = False
            while not done:
                _, done = downloader.next_chunk()
        print(f"{filename} Google Drive'dan muvaffaqiyatli yuklab olindi.")
        return True
    except Exception as e:
        print(f"Drive'dan yuklab olishda xatolik ({filename}): {e}")
        return False


def get_or_create_drive_folder(service, folder_name, parent_id):
    safe_name = folder_name.replace("'", "\\'")
    query = (
        f"'{parent_id}' in parents and name='{safe_name}' "
        f"and mimeType='application/vnd.google-apps.folder' and trashed=false"
    )
    results = (
        service.files()
        .list(
            q=query,
            fields="files(id, name)",
            supportsAllDrives=True,
            includeItemsFromAllDrives=True,
        )
        .execute()
    )
    folders = results.get("files", [])
    if folders:
        return folders[0]["id"]

    file_metadata = {
        "name": folder_name,
        "mimeType": "application/vnd.google-apps.folder",
        "parents": [parent_id],
    }
    folder = (
        service.files()
        .create(body=file_metadata, fields="id", supportsAllDrives=True)
        .execute()
    )
    return folder["id"]


def resolve_unique_drive_filename(service, parent_id, desired_filename):
    """Agar papkada shu nomli fayl bor bo'lsa, 'name (1).jpg' ko'rinishida yangi nom beradi."""
    base, ext = os.path.splitext(desired_filename)
    candidate = desired_filename
    counter = 1

    while True:
        safe_name = candidate.replace("'", "\\'")
        query = f"'{parent_id}' in parents and name='{safe_name}' and trashed=false"
        results = (
            service.files()
            .list(
                q=query,
                fields="files(id, name)",
                supportsAllDrives=True,
                includeItemsFromAllDrives=True,
            )
            .execute()
        )
        if not results.get("files", []):
            return candidate
        candidate = f"{base} ({counter}){ext}"
        counter += 1


def upload_file_to_drive(
    file_path, filename, subfolder_name=None, parent_root_id=None, mimetype="image/jpeg"
):
    try:
        service = get_drive_service()
        root_id = parent_root_id or DRIVE_FOLDER_ID
        if not service:
            return (
                False,
                "OAuth ózgarıwshıları tabılmadı yamasa Google Drive jalǵanbadı.",
            )
        if not root_id:
            return False, "Papka ID (root_id) kórsetilmegen."
        if not os.path.exists(file_path) or os.path.getsize(file_path) == 0:
            return False, "Lokal súwret faylı bos yamasa joq."

        parent_id = root_id
        if subfolder_name:
            parent_id = get_or_create_drive_folder(service, subfolder_name, root_id)

        final_name = resolve_unique_drive_filename(service, parent_id, filename)
        media = MediaFileUpload(file_path, mimetype=mimetype, resumable=True)
        file_metadata = {"name": final_name, "parents": [parent_id]}
        service.files().create(
            body=file_metadata,
            media_body=media,
            fields="id",
            supportsAllDrives=True,
        ).execute()

        print(f"{final_name} -> '{subfolder_name or root_id}' papkasına júklendi.")
        return True, final_name
    except Exception as e:
        err_text = str(e)
        print(f"Drive'ga júklewde qátelik ({filename}): {err_text}")
        return False, err_text


print("Google Drive'dan fayllar tekserilip atır hám júklenip atır...")
download_file_from_drive("ear_biometric_model.h5", MODEL_PATH)
download_file_from_drive("label_encoder.pkl", ENCODER_PATH)
download_file_from_drive("Meta (1).xlsx", META_PATH)

model = None
label_encoder = None
user_states = {}


def load_resources():
    global model, label_encoder
    if os.path.exists(MODEL_PATH):
        model = tf.keras.models.load_model(MODEL_PATH)
    if os.path.exists(ENCODER_PATH):
        label_encoder = joblib.load(ENCODER_PATH)
        if hasattr(label_encoder, "classes_"):
            print(
                f"Júklengen klaslar ({len(label_encoder.classes_)} ta): {list(label_encoder.classes_)}"
            )


load_resources()


def preprocess_image(img_bytes):
    nparr = np.frombuffer(img_bytes, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if img is None:
        return None
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (128, 128))
    img = img.astype("float32") / 255.0
    return np.expand_dims(img, axis=0)


def ask_next_angle(chat_id, person_name, step_index, prefix_text=""):
    _, angle_desc = ANGLES[step_index]
    text = (
        f"{prefix_text}"
        f"📸 {step_index + 1}/{TOTAL_ANGLES}-súwret ('{person_name}'):\n"
        f"Ótinish, {angle_desc}ni jiberiń."
    )
    bot.send_message(chat_id, text, reply_markup=cancel_keyboard())


@bot.message_handler(commands=["start"])
def send_welcome(message):
    user_states[message.chat.id] = None
    bot.reply_to(
        message,
        "Qulaq biometrik identifikatsiya botına xosh kelipsiz.",
        reply_markup=main_menu_keyboard(),
    )


@bot.message_handler(func=lambda message: message.text == BTN_CANCEL)
def cancel_action(message):
    user_states[message.chat.id] = None
    bot.reply_to(
        message,
        "Process biykar etildi.",
        reply_markup=main_menu_keyboard(),
    )


@bot.message_handler(func=lambda message: message.text == BTN_RECOGNIZE)
def start_recognition(message):
    user_states[message.chat.id] = "recognition"
    bot.reply_to(
        message,
        "Anıqlaw ushın qulaq súwretin jiberiń.",
        reply_markup=cancel_keyboard(),
    )


@bot.message_handler(func=lambda message: message.text == BTN_ADD)
def start_addition(message):
    user_states[message.chat.id] = "addition_name"
    bot.reply_to(
        message,
        "Jańa shaxstıń atın kiritiń (mısalı: Iniyatdin):",
        reply_markup=cancel_keyboard(),
    )


@bot.message_handler(
    func=lambda message: user_states.get(message.chat.id) == "addition_name"
)
def get_person_name(message):
    person_name = message.text.strip()
    if not person_name:
        bot.reply_to(message, "Bos bolmaǵan at kiritiń.")
        return

    user_states[message.chat.id] = {
        "state": "addition_photo",
        "name": person_name,
        "step": 0,
    }
    ask_next_angle(
        message.chat.id,
        person_name,
        0,
        prefix_text=f"Raxmet aǵa! '{person_name}' ushın {TOTAL_ANGLES} dana rakursda súwret alamız.\n\n",
    )


@bot.message_handler(content_types=["photo"])
def handle_photo(message):
    chat_id = message.chat.id
    state = user_states.get(chat_id)

    if not state:
        bot.reply_to(
            message,
            "Aldın túymelerden birin tanlań.",
            reply_markup=main_menu_keyboard(),
        )
        return

    file_info = bot.get_file(message.photo[-1].file_id)
    downloaded_file = bot.download_file(file_info.file_path)

    if state == "recognition":
        if model is None or label_encoder is None:
            bot.reply_to(
                message,
                "Model yamasa encoder ele júklenbegen.",
                reply_markup=main_menu_keyboard(),
            )
            return

        img = preprocess_image(downloaded_file)
        if img is None:
            bot.reply_to(
                message, "Súwretti oqıp bolmadı. Ótinish, basqa súwret jiberiń."
            )
            return

        preds = model.predict(img, verbose=0)[0]
        top_indices = np.argsort(preds)[::-1][:3]

        top_name = label_encoder.inverse_transform([int(top_indices[0])])[0]
        top_conf = float(preds[int(top_indices[0])]) * 100.0

        other_lines = []
        for idx in top_indices[1:]:
            name_i = label_encoder.inverse_transform([int(idx)])[0]
            conf_i = float(preds[int(idx)]) * 100.0
            other_lines.append(f"• {name_i}: {conf_i:.2f}%")

        others_text = "\n".join(other_lines)
        bot.reply_to(
            message,
            f"👤 Eń jaqın maslıq: {top_name}\n"
            f"📊 Anıqlanıw dárejesi: {top_conf:.2f}%\n\n"
            f"Basqa jaqın variantlar:\n{others_text}",
            reply_markup=main_menu_keyboard(),
        )
        user_states[chat_id] = None

    elif isinstance(state, dict) and state.get("state") == "addition_photo":
        person_name = state.get("name")
        step = state.get("step", 0)
        angle_slug, _ = ANGLES[step]

        person_dir = os.path.join(DATA_DIR, person_name)
        os.makedirs(person_dir, exist_ok=True)

        desired_filename = f"{angle_slug}.jpg"
        local_img_path = os.path.join(person_dir, desired_filename)

        with open(local_img_path, "wb") as f:
            f.write(downloaded_file)

        ok, info_msg = upload_file_to_drive(
            local_img_path,
            desired_filename,
            subfolder_name=person_name,
            parent_root_id=ARCHIVE_FOLDER_ID,
            mimetype="image/jpeg",
        )

        if not ok:
            bot.reply_to(
                message,
                f"❌ Google Drive'ga júklewde qátelik júz berdi ({step + 1}/{TOTAL_ANGLES}-súwret):\n{info_msg}\n\n"
                f"Sol rakursdagı súwretti qaytadan jiberiń yamasa '{BTN_CANCEL}' túymesin basıń.",
                reply_markup=cancel_keyboard(),
            )
            return

        next_step = step + 1
        if next_step < TOTAL_ANGLES:
            state["step"] = next_step
            user_states[chat_id] = state
            ask_next_angle(
                chat_id,
                person_name,
                next_step,
                prefix_text=f"✅ {step + 1}/{TOTAL_ANGLES}-súwret ({info_msg}) júklendi.\n\n",
            )
        else:
            user_states[chat_id] = None
            bot.reply_to(
                message,
                f"🎉 '{person_name}' ushın barlıq {TOTAL_ANGLES} rakursdagı súwret bir papkaǵa (archive (1) -> '{person_name}') júklendi!\n\n"
                f"Endi Google Colab'da oqıtıw kodın iske túsiriń hám Railway'da bottı Restart etiń.",
                reply_markup=main_menu_keyboard(),
            )


if __name__ == "__main__":
    print("Bot iske tústi...")
    bot.polling(none_stop=True)
