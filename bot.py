import io
import os
import shutil
import threading
import cv2
import joblib
import numpy as np
import telebot
from google.oauth2.credentials import Credentials as OAuthCredentials
from googleapiclient.discovery import build
from googleapiclient.http import MediaFileUpload, MediaIoBaseDownload
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from telebot import types
import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import Dense, Dropout, GlobalAveragePooling2D
from tensorflow.keras.models import Model
from tensorflow.keras.preprocessing.image import ImageDataGenerator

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
TRAIN_TEMP_DIR = "train_archive_temp"
os.makedirs(DATA_DIR, exist_ok=True)

MODEL_PATH = os.path.join(DATA_DIR, "ear_biometric_model.h5")
ENCODER_PATH = os.path.join(DATA_DIR, "label_encoder.pkl")
META_PATH = os.path.join(DATA_DIR, "Meta (1).xlsx")

IMG_SIZE = (128, 128)
EPOCHS = 35
IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".webp")
FOLDER_MIME = "application/vnd.google-apps.folder"

BTN_RECOGNIZE = "🔍 Qulaqtı anıqlaw"
BTN_ADD = "➕ Jańa qulaq qosıw"
BTN_RETRAIN = "🔄 Modeldi qayta oqitiw"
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


def retrain_prompt_keyboard():
    markup = types.ReplyKeyboardMarkup(row_width=1, resize_keyboard=True)
    markup.add(types.KeyboardButton(BTN_RETRAIN))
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


def list_all_children(service, folder_id):
    """Berilgan papkadagi barcha fayl/papkalarni nextPageToken orqali to'liq qaytaradi."""
    items = []
    page_token = None
    query = f"'{folder_id}' in parents and trashed=false"

    while True:
        resp = (
            service.files()
            .list(
                q=query,
                fields="nextPageToken, files(id, name, mimeType)",
                pageSize=200,
                pageToken=page_token,
                supportsAllDrives=True,
                includeItemsFromAllDrives=True,
            )
            .execute()
        )
        items.extend(resp.get("files", []))
        page_token = resp.get("nextPageToken")
        if not page_token:
            break

    return items


def download_file_by_id(service, file_id, target_path):
    os.makedirs(os.path.dirname(target_path), exist_ok=True)
    request = service.files().get_media(fileId=file_id)
    with io.FileIO(target_path, "wb") as fh:
        downloader = MediaIoBaseDownload(fh, request)
        done = False
        while not done:
            _, done = downloader.next_chunk()


def download_file_from_drive(filename, target_path):
    try:
        service = get_drive_service()
        if not service or not DRIVE_FOLDER_ID:
            return False

        safe_name = filename.replace("'", "\\'")
        query = f"'{DRIVE_FOLDER_ID}' in parents and name='{safe_name}' and trashed=false"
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

        download_file_by_id(service, files[0]["id"], target_path)
        print(f"{filename} Google Drive'dan muvaffaqiyatli yuklab olindi.")
        return True
    except Exception as e:
        print(f"Drive'dan yuklab olishda xatolik ({filename}): {e}")
        return False


def get_or_create_drive_folder(service, folder_name, parent_id):
    safe_name = folder_name.replace("'", "\\'")
    query = (
        f"'{parent_id}' in parents and name='{safe_name}' "
        f"and mimeType='{FOLDER_MIME}' and trashed=false"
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
        "mimeType": FOLDER_MIME,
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
    file_path,
    filename,
    subfolder_name=None,
    parent_root_id=None,
    mimetype="image/jpeg",
    overwrite_existing=False,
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

        media = MediaFileUpload(file_path, mimetype=mimetype, resumable=True)
        if overwrite_existing:
            safe_name = filename.replace("'", "\\'")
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
            existing_files = results.get("files", [])
            if existing_files:
                service.files().update(
                    fileId=existing_files[0]["id"],
                    media_body=media,
                    supportsAllDrives=True,
                ).execute()
                print(f"{filename} -> '{subfolder_name or root_id}' papkasına jańalandı.")
                return True, filename

        final_name = resolve_unique_drive_filename(service, parent_id, filename)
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


def _download_folder_recursive(service, folder_id, local_dir):
    """Papkadagi barcha ichki papka va rasmlarni chuqurlik bo'yicha rekursiv yuklaydi."""
    os.makedirs(local_dir, exist_ok=True)
    children = list_all_children(service, folder_id)

    for item in children:
        name = item["name"]
        mime = item.get("mimeType", "")
        item_id = item["id"]

        if mime == FOLDER_MIME:
            sub_local_dir = os.path.join(local_dir, name)
            _download_folder_recursive(service, item_id, sub_local_dir)
        elif name.lower().endswith(IMAGE_EXTENSIONS):
            target_file = os.path.join(local_dir, name)
            download_file_by_id(service, item_id, target_file)


def download_archive_from_drive(service, folder_id, local_dir):
    """archive (1) ichidagi barcha darajadagi papkalar va rasmlarni lokal papkaga yuklaydi."""
    if os.path.exists(local_dir):
        shutil.rmtree(local_dir)
    os.makedirs(local_dir, exist_ok=True)
    _download_folder_recursive(service, folder_id, local_dir)
    return local_dir


print("Google Drive'dan fayllar tekserilip atır hám júklenip atır...")
download_file_from_drive("ear_biometric_model.h5", MODEL_PATH)
download_file_from_drive("label_encoder.pkl", ENCODER_PATH)
download_file_from_drive("Meta (1).xlsx", META_PATH)

model = None
label_encoder = None
user_states = {}
training_lock = threading.Lock()
is_training = False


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
    img = cv2.resize(img, IMG_SIZE)
    img = img.astype("float32") / 255.0
    return np.expand_dims(img, axis=0)


def train_model_from_archive():
    """archive (1) va ichki papkalardagi rasmlar asosida MobileNetV2 modelini qayta o'qitadi."""
    global is_training
    try:
        service = get_drive_service()
        if not service:
            return False, "Google Drive OAuth jalǵanbadı."
        if not ARCHIVE_FOLDER_ID:
            return False, "ARCHIVE_FOLDER_ID kórsetilmegen."
        if not DRIVE_FOLDER_ID:
            return False, "DRIVE_FOLDER_ID kórsetilmegen."

        download_archive_from_drive(service, ARCHIVE_FOLDER_ID, TRAIN_TEMP_DIR)

        images = []
        labels = []
        for root, _, files in os.walk(TRAIN_TEMP_DIR):
            for file in files:
                if file.lower().endswith(IMAGE_EXTENSIONS):
                    img_path = os.path.join(root, file)
                    img = cv2.imread(img_path)
                    if img is not None:
                        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                        img = cv2.resize(img, IMG_SIZE)
                        images.append(img)
                        labels.append(os.path.basename(root))

        if len(images) < 2:
            return False, "Oqıtıw ushın súwretler jetkiliksiz (keminde 2 súwret kerek)."

        X = np.array(images, dtype="float32") / 255.0
        y = np.array(labels)

        unique_classes, counts = np.unique(y, return_counts=True)
        if len(unique_classes) < 2:
            return False, "Oqıtıw ushın keminde 2 túrli adam (papka) kerek."

        le = LabelEncoder()
        y_encoded = le.fit_transform(y)
        y_categorical = tf.keras.utils.to_categorical(y_encoded)
        joblib.dump(le, ENCODER_PATH)

        can_stratify = np.min(counts) >= 2 and len(X) >= len(unique_classes) * 2
        if len(X) >= len(unique_classes) + 2:
            X_train, X_test, y_train, y_test = train_test_split(
                X,
                y_categorical,
                test_size=0.2,
                random_state=42,
                stratify=y_encoded if can_stratify else None,
            )
            validation_data = (X_test, y_test)
        else:
            X_train, y_train = X, y_categorical
            validation_data = None

        datagen = ImageDataGenerator(
            rotation_range=15,
            width_shift_range=0.1,
            height_shift_range=0.1,
            shear_range=0.1,
            zoom_range=0.1,
            horizontal_flip=True,
            fill_mode="nearest",
        )

        base_model = MobileNetV2(
            weights="imagenet", include_top=False, input_shape=(128, 128, 3)
        )
        base_model.trainable = False

        x = base_model.output
        x = GlobalAveragePooling2D()(x)
        x = Dense(128, activation="relu")(x)
        x = Dropout(0.4)(x)
        predictions = Dense(len(le.classes_), activation="softmax")(x)

        new_model = Model(inputs=base_model.input, outputs=predictions)
        new_model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
            loss="categorical_crossentropy",
            metrics=["accuracy"],
        )

        batch_sz = min(16, max(1, len(X_train)))
        history = new_model.fit(
            datagen.flow(X_train, y_train, batch_size=batch_sz),
            epochs=EPOCHS,
            validation_data=validation_data,
            verbose=0,
        )

        new_model.save(MODEL_PATH)

        ok_model, err_model = upload_file_to_drive(
            MODEL_PATH,
            "ear_biometric_model.h5",
            parent_root_id=DRIVE_FOLDER_ID,
            mimetype="application/octet-stream",
            overwrite_existing=True,
        )
        if not ok_model:
            return False, f"Modeldi Drive'ga júklewde qátelik: {err_model}"

        ok_enc, err_enc = upload_file_to_drive(
            ENCODER_PATH,
            "label_encoder.pkl",
            parent_root_id=DRIVE_FOLDER_ID,
            mimetype="application/octet-stream",
            overwrite_existing=True,
        )
        if not ok_enc:
            return False, f"Encoderdi Drive'ga júklewde qátelik: {err_enc}"

        load_resources()

        final_acc = history.history.get("accuracy", [0.0])[-1] * 100.0
        summary = (
            f"✅ Model tabıslı qayta oqıtıldı hám jańalandı!\n"
            f"• Súwretler sanı: {len(X)}\n"
            f"• Klaslar ({len(le.classes_)})\n"
            f"• Juwmaqlawshı accuracy: {final_acc:.2f}%"
        )
        return True, summary
    except Exception as e:
        return False, f"Oqıtıw waqtında qátelik: {e}"
    finally:
        if os.path.exists(TRAIN_TEMP_DIR):
            shutil.rmtree(TRAIN_TEMP_DIR, ignore_errors=True)
        with training_lock:
            is_training = False


def retrain_worker(chat_id):
    ok, msg = train_model_from_archive()
    bot.send_message(chat_id, msg, reply_markup=main_menu_keyboard())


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


@bot.message_handler(func=lambda message: message.text == BTN_RETRAIN)
def start_retrain(message):
    global is_training
    chat_id = message.chat.id
    state = user_states.get(chat_id)

    if state != "ready_to_retrain":
        bot.reply_to(
            message,
            "Aldın 7 rakursdagı súwretti tolıq qosıń.",
            reply_markup=main_menu_keyboard(),
        )
        return

    user_states[chat_id] = None

    with training_lock:
        if is_training:
            bot.reply_to(
                message,
                "⏳ Model házir oqıtılıp atır. Pitkenshe kútiń...",
                reply_markup=main_menu_keyboard(),
            )
            return
        is_training = True

    bot.reply_to(
        message,
        f"🔄 archive (1) papkasınan súwretler júklenip, model ({EPOCHS} epoch) qayta oqıtılıp atır...\n"
        f"Bul biraz waqıt alıwı múmkin, ótinish kútiń.",
        reply_markup=main_menu_keyboard(),
    )
    threading.Thread(target=retrain_worker, args=(chat_id,), daemon=True).start()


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
            user_states[chat_id] = "ready_to_retrain"
            bot.reply_to(
                message,
                f"🎉 '{person_name}' ushın barlıq {TOTAL_ANGLES} rakursdagı súwret bir papkaǵa (archive (1) -> '{person_name}') júklendi!\n\n"
                f"Endi '{BTN_RETRAIN}' túymesin basıp modeldi jańalawıńız múmkin.",
                reply_markup=retrain_prompt_keyboard(),
            )


if __name__ == "__main__":
    print("Bot iske tústi...")
    bot.polling(none_stop=True)
