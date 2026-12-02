import io
import json
import os
import cv2
import joblib
import numpy as np
import pandas as pd
import telebot
from google.oauth2.service_account import Credentials
from googleapiclient.discovery import build
from googleapiclient.http import MediaFileUpload, MediaIoBaseDownload
from telebot import types
import tensorflow as tf

BOT_TOKEN = os.environ.get("BOT_TOKEN")
DRIVE_FOLDER_ID = os.environ.get("DRIVE_FOLDER_ID")
GOOGLE_CREDENTIALS_JSON = os.environ.get("GOOGLE_CREDENTIALS_JSON")

bot = telebot.TeleBot(BOT_TOKEN)
DATA_DIR = "data"
os.makedirs(DATA_DIR, exist_ok=True)

MODEL_PATH = os.path.join(DATA_DIR, "ear_biometric_model.h5")
ENCODER_PATH = os.path.join(DATA_DIR, "label_encoder.pkl")
META_PATH = os.path.join(DATA_DIR, "Meta (1).xlsx")


def get_drive_service():
    if not GOOGLE_CREDENTIALS_JSON:
        print("GOOGLE_CREDENTIALS_JSON o'rnatilmagan!")
        return None
    creds_dict = json.loads(GOOGLE_CREDENTIALS_JSON)
    creds = Credentials.from_service_account_info(
        creds_dict, scopes=["https://www.googleapis.com/auth/drive"]
    )
    return build("drive", "v3", credentials=creds)


def download_file_from_drive(filename, target_path):
    try:
        service = get_drive_service()
        if not service or not DRIVE_FOLDER_ID:
            return False

        query = f"'{DRIVE_FOLDER_ID}' in parents and name='{filename}' and trashed=false"
        results = service.files().list(q=query, fields="files(id, name)").execute()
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


def upload_file_to_drive(file_path, filename):
    try:
        service = get_drive_service()
        if not service or not DRIVE_FOLDER_ID:
            return False

        query = f"'{DRIVE_FOLDER_ID}' in parents and name='{filename}' and trashed=false"
        results = service.files().list(q=query, fields="files(id, name)").execute()
        files = results.get("files", [])

        media = MediaFileUpload(file_path, resumable=True)
        if files:
            file_id = files[0]["id"]
            service.files().update(fileId=file_id, media_body=media).execute()
        else:
            file_metadata = {"name": filename, "parents": [DRIVE_FOLDER_ID]}
            service.files().create(
                body=file_metadata, media_body=media, fields="id"
            ).execute()

        print(f"{filename} Google Drive'ga muvaffaqiyatli yuklandi.")
        return True
    except Exception as e:
        print(f"Drive'ga yuklashda xatolik ({filename}): {e}")
        return False


print("Google Drive'dan fayllar tekshirilmoqda va yuklanmoqda...")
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


load_resources()


def preprocess_image(img_bytes):
    nparr = np.frombuffer(img_bytes, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    img = cv2.resize(img, (128, 128))
    img = img / 255.0
    return np.expand_dims(img, axis=0)


@bot.message_handler(commands=["start"])
def send_welcome(message):
    markup = types.ReplyKeyboardMarkup(row_width=2, resize_keyboard=True)
    btn1 = types.KeyboardButton("🔍 Quloqni aniqlash")
    btn2 = types.KeyboardButton("➕ Yangi quloq qo'shish")
    markup.add(btn1, btn2)
    bot.reply_to(
        message,
        "Xush kelibsiz! Quloq biometrik identifikatsiya botiga xush kelibsiz.",
        reply_markup=markup,
    )


@bot.message_handler(func=lambda message: message.text == "🔍 Quloqni aniqlash")
def start_recognition(message):
    user_states[message.chat.id] = "recognition"
    bot.reply_to(message, "Iltimos, aniqlash uchun quloq rasmini yuboring.")


@bot.message_handler(func=lambda message: message.text == "➕ Yangi quloq qo'shish")
def start_addition(message):
    user_states[message.chat.id] = "addition_name"
    bot.reply_to(message, "Yangi shaxsning ismini kiriting:")


@bot.message_handler(
    func=lambda message: user_states.get(message.chat.id) == "addition_name"
)
def get_person_name(message):
    user_states[message.chat.id] = {"state": "addition_photo", "name": message.text}
    bot.reply_to(message, f"Rahmat. Endi '{message.text}' uchun quloq rasmini yuboring.")


@bot.message_handler(content_types=["photo"])
def handle_photo(message):
    chat_id = message.chat.id
    state = user_states.get(chat_id)

    if not state:
        bot.reply_to(message, "Iltimos, avval tugmalardan birini tanlang.")
        return

    file_info = bot.get_file(message.photo[-1].file_id)
    downloaded_file = bot.download_file(file_info.file_path)

    if state == "recognition":
        if model is None or label_encoder is None:
            bot.reply_to(message, "Model yoki encoder hali yuklanmagan.")
            return

        img = preprocess_image(downloaded_file)
        preds = model.predict(img)
        idx = int(np.argmax(preds[0]))
        confidence = float(preds[0][idx]) * 100
        person_name = label_encoder.inverse_transform([idx])[0]

        bot.reply_to(
            message,
            f"👤 Shaxs: **{person_name}**\n📊 Ishonch foizi: **{confidence:.2f}%**",
            parse_mode="Markdown",
        )
        user_states[chat_id] = None

    elif isinstance(state, dict) and state.get("state") == "addition_photo":
        person_name = state.get("name")
        person_dir = os.path.join(DATA_DIR, person_name)
        os.makedirs(person_dir, exist_ok=True)

        img_name = f"{person_name}_photo_{len(os.listdir(person_dir)) + 1}.jpg"
        local_img_path = os.path.join(person_dir, img_name)

        with open(local_img_path, "wb") as f:
            f.write(downloaded_file)

        bot.reply_to(message, "Rasm saqlandi. Google Drive bilan sinxronlanmoqda...")
        upload_file_to_drive(local_img_path, img_name)
        bot.reply_to(
            message,
            f"✅ '{person_name}' uchun yangi quloq rasmi saqlandi va Drive bilan sinxronlashtirildi!",
        )
        user_states[chat_id] = None


print("Bot ishga tushdi...")
bot.polling(none_stop=True)