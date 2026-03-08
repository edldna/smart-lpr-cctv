import os
import sys
import hashlib

# Permite importar o arquivo config da raiz do projeto
# Isso tem que ocorrer antes de outros imports para evitar problemas de path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import logging
from telegram import Update
from telegram.ext import Application, CommandHandler, MessageHandler, filters, ContextTypes, ConversationHandler

# Configuração de logs
logging.basicConfig(format='%(asctime)s - %(name)s - %(levelname)s - %(message)s', level=logging.INFO)

from config import BOT_TOKEN, WAITING_PASSWORD, SECRET_PASSWORD_HASH, AUTHORIZED_USERS_FILE

# Definição dos estados da conversa
WAITING_NAME = 2

def load_authorized_users():
    users = set()
    try:
        with open(AUTHORIZED_USERS_FILE, "r") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                # Split by comma in case the file has ID,Name format. 
                # We only need the ID for verification purposes here.
                parts = line.split(",", 1)
                users.add(parts[0].strip())
        return users
    except FileNotFoundError:
        return users

def save_user(user_id, name=""):
    with open(AUTHORIZED_USERS_FILE, "a") as f:
        if name:
            f.write(f"{user_id},{name}\n")
        else:
            f.write(f"{user_id}\n")

async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    user_id = str(update.effective_chat.id)
    authorized_users = load_authorized_users()

    if user_id in authorized_users:
        await update.message.reply_text("Você já está na lista de recebimento!")
        return ConversationHandler.END
    
    await update.message.reply_text("Olá! Para receber as notificações, por favor, digite a senha de acesso:")
    return WAITING_PASSWORD

async def check_password(update: Update, context: ContextTypes.DEFAULT_TYPE):
    user_id = str(update.effective_chat.id)
    user_input = update.message.text
    
    # Hash the user input for secure comparison
    user_input_hash = hashlib.sha256(user_input.encode()).hexdigest()

    if user_input_hash == SECRET_PASSWORD_HASH:
        user = update.effective_user
        name_parts = []
        if user.first_name: name_parts.append(user.first_name)
        if user.last_name: name_parts.append(user.last_name)
        
        full_name = " ".join(name_parts).strip()
        
        if full_name:
            save_user(user_id, full_name)
            await update.message.reply_text(f"✅ Senha correta, {full_name}! Você foi adicionado à lista e passará a receber as fotos.")
            return ConversationHandler.END
        else:
            await update.message.reply_text("✅ Senha correta! Por favor, digite o seu nome para concluir o registro:")
            return WAITING_NAME
    else:
        await update.message.reply_text("❌ Senha incorreta. Acesso negado. Tente novamente com /start.")
        return ConversationHandler.END

async def check_name(update: Update, context: ContextTypes.DEFAULT_TYPE):
    user_id = str(update.effective_chat.id)
    user_name = update.message.text.strip()
    
    save_user(user_id, user_name)
    await update.message.reply_text(f"✅ Obrigado, {user_name}! Seu registro foi concluído e você passará a receber as fotos.")
    return ConversationHandler.END

async def cancel(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text("Operação cancelada.")
    return ConversationHandler.END

def main():
    if not BOT_TOKEN or BOT_TOKEN == "SEU_TOKEN_AQUI":
        logging.error("BOT_TOKEN não configurado. Não é possível iniciar o bot.")
        return

    application = Application.builder().token(BOT_TOKEN).build()

    conv_handler = ConversationHandler(
        entry_points=[CommandHandler("start", start), MessageHandler(filters.TEXT & (~filters.COMMAND), start)],
        states={
            WAITING_PASSWORD: [MessageHandler(filters.TEXT & (~filters.COMMAND), check_password)],
            WAITING_NAME: [MessageHandler(filters.TEXT & (~filters.COMMAND), check_name)],
        },
        fallbacks=[CommandHandler("cancel", cancel)],
    )

    application.add_handler(conv_handler)
    application.run_polling()

if __name__ == "__main__":
    main()