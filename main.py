#!/usr/bin/env python3
"""
Telegram Bot for Channel Membership Management
Manages user access based on channel subscription with Italian interface
"""

import telebot
from telebot import types
import time
import logging
import random
import string
import os
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
from config import BOT_TOKEN, CHANNEL_ID, CHANNEL_LINK, MESSAGES, BUTTONS, LOCAL_MODEL_PATH, MAX_NEW_TOKENS, TEMPERATURE, FREE_MESSAGES_LIMIT, CREDITS_PER_MESSAGE

# Fake profiles database
FAKE_PROFILES = [
    {
        "nome": "Sofia",
        "eta": 22,
        "foto": "https://i.imgur.com/dJ8k2Vm.jpg"
    },
    {
        "nome": "Giulia",
        "eta": 24,
        "foto": "https://i.imgur.com/fX9mN4p.jpg"
    },
    {
        "nome": "Martina",
        "eta": 21,
        "foto": "https://i.imgur.com/hK7vR2s.jpg"
    },
    {
        "nome": "Francesca",
        "eta": 26,
        "foto": "https://i.imgur.com/bL3nM8q.jpg"
    },
    {
        "nome": "Chiara",
        "eta": 23,
        "foto": "https://i.imgur.com/rT6wP9m.jpg"
    },
    {
        "nome": "Alessia",
        "eta": 25,
        "foto": "https://i.imgur.com/sQ4vX7k.jpg"
    },
    {
        "nome": "Valentina",
        "eta": 20,
        "foto": "https://i.imgur.com/mH8nL5r.jpg"
    },
    {
        "nome": "Elena",
        "eta": 27,
        "foto": "https://i.imgur.com/nK9pQ3w.jpg"
    },
    {
        "nome": "Camilla",
        "eta": 22,
        "foto": "https://i.imgur.com/vR4sT8m.jpg"
    },
    {
        "nome": "Aurora",
        "eta": 24,
        "foto": "https://i.imgur.com/wP7nM6q.jpg"
    }
]

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Initialize local AI model
logger.info("Loading local AI model...")
try:
    tokenizer = AutoTokenizer.from_pretrained(LOCAL_MODEL_PATH)
    model = AutoModelForCausalLM.from_pretrained(
        LOCAL_MODEL_PATH,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        device_map="auto" if torch.cuda.is_available() else None
    )

    # Create text generation pipeline
    text_generator = pipeline(
        "text-generation",
        model=model,
        tokenizer=tokenizer,
        device=0 if torch.cuda.is_available() else -1
    )
    logger.info("Local AI model loaded successfully!")
except Exception as e:
    logger.error(f"Error loading local AI model: {e}")
    text_generator = None

# Initialize bot
bot = telebot.TeleBot(BOT_TOKEN)

# Database file for users
DATABASE_FILE = "users_database.txt"

# Admin user IDs - restricted to specific users
ADMIN_IDS = [7839114402, 7517832119]

# Chat state tracking
user_chat_states = {}  # user_id: {'in_chat': bool, 'messages_sent': int, 'current_profile': dict, 'conversation_history': list, 'conversation_stats': dict}

def generate_user_id():
    """
    Generate a unique 5-character alphanumeric ID
    """
    return ''.join(random.choices(string.ascii_uppercase + string.digits, k=5))

def load_user_database():
    """
    Load users from database file
    Returns dictionary with user_id as key and user data as value
    """
    users = {}
    if os.path.exists(DATABASE_FILE):
        try:
            with open(DATABASE_FILE, 'r', encoding='utf-8') as f:
                for line in f:
                    line = line.strip()
                    if line and '|' in line:
                        parts = line.split('|')
                        if len(parts) >= 3:
                            telegram_id = int(parts[0])
                            unique_id = parts[1]
                            credits = int(parts[2])
                            city = parts[3] if len(parts) > 3 else "non selezionata"
                            free_messages_used = int(parts[4]) if len(parts) > 4 else 0
                            users[telegram_id] = {
                                'unique_id': unique_id,
                                'credits': credits,
                                'city': city,
                                'free_messages_used': free_messages_used
                            }
        except Exception as e:
            logger.error(f"Error loading database: {e}")
    return users

def save_user_to_database(telegram_id, unique_id, credits, city="non selezionata", free_messages_used=0):
    """
    Save or update user in database file
    """
    try:
        users = load_user_database()
        # Preserve existing values if not provided
        if telegram_id in users:
            if city == "non selezionata":
                city = users[telegram_id].get('city', "non selezionata")
            if free_messages_used == 0:
                free_messages_used = users[telegram_id].get('free_messages_used', 0)

        users[telegram_id] = {
            'unique_id': unique_id,
            'credits': credits,
            'city': city,
            'free_messages_used': free_messages_used
        }

        with open(DATABASE_FILE, 'w', encoding='utf-8') as f:
            for t_id, data in users.items():
                f.write(f"{t_id}|{data['unique_id']}|{data['credits']}|{data['city']}|{data.get('free_messages_used', 0)}\n")
    except Exception as e:
        logger.error(f"Error saving to database: {e}")

def get_or_create_user(telegram_id):
    """
    Get user data or create new user if doesn't exist
    """
    users = load_user_database()
    if telegram_id in users:
        user_data = users[telegram_id]
        return (user_data['unique_id'], user_data['credits'],
                user_data.get('city', "non selezionata"),
                user_data.get('free_messages_used', 0))
    else:
        # Create new user with unique ID and 0 credits
        unique_id = generate_user_id()
        # Ensure unique ID is actually unique
        while any(data['unique_id'] == unique_id for data in users.values()):
            unique_id = generate_user_id()

        save_user_to_database(telegram_id, unique_id, 0, "non selezionata", 0)
        return unique_id, 0, "non selezionata", 0

def find_user_by_unique_id(unique_id):
    """
    Find user by their unique ID, returns telegram_id, credits and city
    """
    users = load_user_database()
    for telegram_id, data in users.items():
        if data['unique_id'] == unique_id:
            return telegram_id, data['credits'], data.get('city', "non selezionata")
    return None, None, None

def is_admin(user_id):
    """
    Check if user is an admin
    """
    return user_id in ADMIN_IDS

def check_channel_membership(user_id):
    """
    Check if user is subscribed to the required channel
    Returns True if subscribed, False otherwise
    """
    try:
        member = bot.get_chat_member(CHANNEL_ID, user_id)
        # User is considered subscribed if they are member, administrator, or creator
        return member.status in ['member', 'administrator', 'creator']
    except Exception as e:
        logger.error(f"Error checking membership for user {user_id}: {e}")
        return False

def create_subscription_keyboard():
    """
    Create inline keyboard with channel link and refresh button
    """
    keyboard = types.InlineKeyboardMarkup(row_width=1)

    # Channel button with direct link
    channel_btn = types.InlineKeyboardButton(
        text=BUTTONS["channel"],
        url=CHANNEL_LINK
    )

    # Refresh button with callback data
    refresh_btn = types.InlineKeyboardButton(
        text=BUTTONS["refresh"],
        callback_data="refresh_membership"
    )

    keyboard.add(channel_btn)
    keyboard.add(refresh_btn)

    return keyboard

def send_subscription_prompt(chat_id):
    """
    Send message prompting user to subscribe to channel
    """
    try:
        keyboard = create_subscription_keyboard()
        bot.send_message(
            chat_id=chat_id,
            text=MESSAGES["not_subscribed"],
            reply_markup=keyboard
        )
    except Exception as e:
        logger.error(f"Error sending subscription prompt to {chat_id}: {e}")

def create_main_keyboard():
    """
    Create main menu keyboard for subscribed users
    """
    keyboard = types.ReplyKeyboardMarkup(row_width=2, resize_keyboard=True)

    # First row - two buttons
    keyboard.add(BUTTONS["new_chat"], BUTTONS["profile"])

    # Second row - one button
    keyboard.add(BUTTONS["buy_credits"])

    return keyboard

def send_welcome_message(chat_id):
    """
    Send welcome message to subscribed users with main menu
    """
    try:
        keyboard = create_main_keyboard()
        bot.send_message(
            chat_id=chat_id,
            text=MESSAGES["welcome"],
            reply_markup=keyboard
        )
    except Exception as e:
        logger.error(f"Error sending welcome message to {chat_id}: {e}")

@bot.message_handler(commands=['start'])
def handle_start(message):
    """
    Handle /start command - check subscription and respond accordingly
    """
    user_id = message.from_user.id
    chat_id = message.chat.id

    logger.info(f"User {user_id} started the bot")

    # Check if user is subscribed to the channel
    if check_channel_membership(user_id):
        send_welcome_message(chat_id)
    else:
        send_subscription_prompt(chat_id)


@bot.callback_query_handler(func=lambda call: call.data == "refresh_membership")
def handle_refresh_callback(call):
    """
    Handle refresh button callback - recheck membership status
    """
    user_id = call.from_user.id
    chat_id = call.message.chat.id
    message_id = call.message.message_id

    logger.info(f"User {user_id} clicked refresh button")

    try:
        # Answer callback query to stop loading indicator
        bot.answer_callback_query(call.id, MESSAGES["checking"])

        # Check current membership status
        if check_channel_membership(user_id):
            # User is now subscribed - delete old message and send welcome
            bot.delete_message(chat_id, message_id)
            send_welcome_message(chat_id)
        else:
            # User still not subscribed - update callback response
            bot.answer_callback_query(
                call.id,
                "❌ Non sei ancora iscritto al canale",
                show_alert=True
            )
    except Exception as e:
        logger.error(f"Error handling refresh callback for user {user_id}: {e}")
        bot.answer_callback_query(call.id, MESSAGES["error"])

def send_pricing_menu(chat_id):
    """
    Send pricing menu with photo and buttons
    """
    try:
        # Create pricing message
        pricing_text = """Scegli il tuo piano:

🔹 Piano Base
100 Crediti - 59€

🔥 Piano Classico (più venduto)
500 Crediti - 169€

👑 Piano Premium
1000 Crediti - 289€"""

        # Create inline keyboard with pricing plans
        keyboard = types.InlineKeyboardMarkup()

        piano_base_btn = types.InlineKeyboardButton(
            text="Piano Base",
            url="https://t.me/KataraDeana?text=Ciao,%20sono%20interessato%20al%20piano%20base."
        )
        piano_classico_btn = types.InlineKeyboardButton(
            text="🔥 Piano Classico",
            url="https://t.me/KataraDeana?text=Ciao,%20sono%20interessato%20al%20piano%20classico."
        )
        piano_elite_btn = types.InlineKeyboardButton(
            text="👑 Piano Premium",
            url="https://t.me/KataraDeana?text=Ciao,%20sono%20interessato%20al%20piano%20premium."
        )

        keyboard.add(piano_base_btn)
        keyboard.add(piano_classico_btn)
        keyboard.add(piano_elite_btn)

        # Send photo with pricing text and buttons
        bot.send_photo(
            chat_id=chat_id,
            photo="https://i.imgur.com/kfIj7Ik.png",
            caption=pricing_text,
            reply_markup=keyboard
        )
    except Exception as e:
        logger.error(f"Error sending pricing menu to {chat_id}: {e}")

@bot.callback_query_handler(func=lambda call: call.data == "show_pricing")
def handle_show_pricing_callback(call):
    """
    Handle show pricing button callback from profile
    """
    user_id = call.from_user.id
    chat_id = call.message.chat.id
    logger.info(f"User {user_id} clicked show pricing button from profile")

    try:
        bot.answer_callback_query(call.id, "Caricamento piani...")
        send_pricing_menu(chat_id)
    except Exception as e:
        logger.error(f"Error handling show pricing callback for user {user_id}: {e}")

@bot.callback_query_handler(func=lambda call: call.data == "select_city")
def handle_select_city_callback(call):
    """
    Handle select city button callback from profile
    """
    user_id = call.from_user.id
    chat_id = call.message.chat.id
    logger.info(f"User {user_id} clicked select city button")

    try:
        bot.answer_callback_query(call.id, "Inserisci la tua città...")
        bot.send_message(chat_id, "📍 Inserisci il nome della tua citta'")

        # Set user state to expect city input
        bot.register_next_step_handler(call.message, process_city_input, user_id)
    except Exception as e:
        logger.error(f"Error handling select city callback for user {user_id}: {e}")

def get_italian_cities():
    """
    Returns a set of valid Italian cities (major cities and provincial capitals)
    """
    return {
        # Capoluoghi di regione e province principali
        'roma', 'milano', 'napoli', 'torino', 'palermo', 'genova', 'bologna', 'firenze', 'bari', 'catania',
        'venezia', 'verona', 'messina', 'padova', 'trieste', 'taranto', 'brescia', 'parma', 'prato', 'modena',
        'reggio calabria', 'reggio emilia', 'perugia', 'livorno', 'ravenna', 'cagliari', 'foggia', 'rimini',
        'salerno', 'ferrara', 'sassari', 'latina', 'giugliano in campania', 'monza', 'siracusa', 'pescara',
        'bergamo', 'forlì', 'trento', 'vicenza', 'terni', 'bolzano', 'novara', 'piacenza', 'ancona', 'andria',
        'arezzo', 'udine', 'cesena', 'lecce', 'pesaro', 'barletta', 'alessandria', 'como', 'pistoia', 'pavia',
        'treviso', 'catanzaro', 'caserta', 'brindisi', 'grosseto', 'asti', 'varese', 'cremona', 'cosenza',
        'vigevano', 'trapani', 'crotone', 'potenza', 'viterbo', 'vercelli', 'cuneo', 'caltanissetta', 'agrigento',
        'matera', 'enna', 'ragusa', 'l\'aquila', 'chieti', 'teramo', 'pescara', 'campobasso', 'isernia',
        'benevento', 'avellino', 'caserta', 'frosinone', 'rieti', 'viterbo', 'tivoli', 'guidonia montecelio',
        'fiumicino', 'pomezia', 'aprilia', 'velletri', 'civitavecchia', 'anzio', 'nettuno', 'marino', 'frascati',
        'genzano di roma', 'albano laziale', 'monterotondo', 'mentana', 'fonte nuova', 'riano', 'fiano romano',
        # Aggiungere altre città importanti
        'aosta', 'pordenone', 'gorizia', 'imperia', 'savona', 'la spezia', 'massa', 'carrara', 'lucca', 'siena',
        'grosseto', 'terni', 'rieti', 'viterbo', 'latina', 'frosinone', 'isernia', 'campobasso', 'teramo',
        'pescara', 'chieti', 'l\'aquila', 'potenza', 'matera', 'cosenza', 'catanzaro', 'reggio calabria',
        'crotone', 'vibo valentia', 'trapani', 'palermo', 'messina', 'agrigento', 'caltanissetta', 'enna',
        'catania', 'ragusa', 'siracusa', 'cagliari', 'sassari', 'nuoro', 'oristano', 'carbonia', 'iglesias',
        'olbia', 'tempio pausania'
    }

def process_city_input(message, user_id):
    """
    Process city input from user - validate that it's a real Italian city
    """
    chat_id = message.chat.id
    city_name = message.text.strip()

    try:
        if not city_name:
            bot.send_message(chat_id, "❌ Nome città non valido. Riprova.")
            return

        # Basic validation - city name should be alphabetic and reasonable length
        if len(city_name) < 2 or len(city_name) > 50:
            bot.send_message(chat_id, "❌ Nome città non valido. Inserisci una città italiana valida.")
            return

        # Normalize city name for comparison
        normalized_city = city_name.lower().strip()
        italian_cities = get_italian_cities()

        # Check if the city is in our list of valid Italian cities
        if normalized_city not in italian_cities:
            bot.send_message(chat_id, "❌ Città non trovata. Inserisci una città italiana valida (es: Roma, Milano, Napoli).")
            return

        # Get current user data
        unique_id, credits, _, free_messages_used = get_or_create_user(user_id)

        # Update user with new city (properly capitalized)
        proper_city_name = city_name.title()
        save_user_to_database(user_id, unique_id, credits, proper_city_name, free_messages_used)

        bot.send_message(chat_id, f"✅ Città aggiornata: {proper_city_name}")

        logger.info(f"User {user_id} updated city to: {proper_city_name}")

    except Exception as e:
        logger.error(f"Error processing city input for user {user_id}: {e}")
        bot.send_message(chat_id, "❌ Errore durante l'aggiornamento della città.")



def create_chat_keyboard():
    """
    Create keyboard for chat mode with new user and end chat buttons
    """
    keyboard = types.ReplyKeyboardMarkup(row_width=2, resize_keyboard=True)
    keyboard.add("🔄 Nuovo Utente", "❌ Termina Chat")
    return keyboard

def load_ai_prompt():
    """
    Load AI prompt from prompt.txt file
    """
    try:
        with open("prompt.txt", "r", encoding="utf-8") as f:
            return f.read().strip()
    except Exception as e:
        logger.error(f"Error loading prompt.txt: {e}")
        # Fallback prompt
        return """Sei {nome}, una ragazza italiana di {eta} anni che chatta su un'app di incontri.
Rispondi in modo naturale, breve e colloquiale in italiano.
Non rivelare mai di essere un AI.
Mantieni le risposte sotto le 10 parole.

Messaggio utente: {user_message}
Rispondi come {nome}:"""

def load_profile_data(profile_name):
    """
    Load detailed profile data from profile files
    """
    try:
        profile_file = f"profiles/{profile_name.lower()}_profile.txt"
        if os.path.exists(profile_file):
            with open(profile_file, "r", encoding="utf-8") as f:
                return f.read().strip()
    except Exception as e:
        logger.error(f"Error loading profile for {profile_name}: {e}")
    return ""

def generate_realistic_prompt(user_message, profile_name, conversation_history=[]):
    """
    Create a simplified and more effective prompt for AI responses with profile context
    """
    # Load the base prompt from file
    base_prompt = load_ai_prompt()

    # Get profile info
    profile = None
    for p in FAKE_PROFILES:
        if p['nome'] == profile_name:
            profile = p
            break

    if not profile:
        profile = {'nome': profile_name, 'eta': 23}

    # Load detailed profile data
    profile_data = load_profile_data(profile_name)

    # Enhanced prompt with profile context for specific questions
    if profile_data and any(keyword in user_message.lower() for keyword in ['sport', 'hobby', 'lavoro', 'studi', 'famiglia', 'dove', 'anni', 'età', 'quando', 'cosa fai', 'che fai']):
        enhanced_prompt = f"""Sei {profile['nome']}, una ragazza italiana di {profile['eta']} anni.
Rispondi come una vera ragazza in chat usando le informazioni del tuo profilo.
Usa solo italiano. Massimo 8 parole per risposta.

PROFILO:
{profile_data}

Messaggio utente: {user_message}
{profile['nome']}:"""
        return enhanced_prompt

    # Create standard prompt for general conversation
    simple_prompt = base_prompt.format(
        nome=profile['nome'],
        eta=profile['eta'],
        user_message=user_message
    )

    return simple_prompt

def query_local_ai(prompt, profile_name, conversation_history=[]):
    """
    Generate intelligent and natural chat responses using local AI model
    """
    try:
        logger.info(f"Generating AI response for prompt: '{prompt}' with profile: {profile_name}")

        # First try the local AI model if available
        if text_generator:
            try:
                # Create realistic conversation prompt
                ai_prompt = generate_realistic_prompt(prompt, profile_name, conversation_history)

                # Generate response using the model with optimized parameters
                response = text_generator(
                    ai_prompt,
                    max_new_tokens=15,  # Much shorter for better quality
                    min_new_tokens=2,   # Minimum length
                    temperature=0.5,    # Lower temperature for coherent responses
                    do_sample=True,
                    pad_token_id=tokenizer.eos_token_id,
                    repetition_penalty=1.5,  # Higher repetition penalty
                    top_p=0.8,          # More focused sampling
                    top_k=30,           # More focused top-k
                    num_return_sequences=1,
                    eos_token_id=tokenizer.eos_token_id
                )[0]['generated_text']

                # Extract only the new response part
                if ai_prompt in response:
                    response = response.replace(ai_prompt, "").strip()

                # Clean the response with improved function
                cleaned_response = clean_ai_response_v2(response, profile_name)

                # If cleaned response is good, use it
                if cleaned_response and 2 <= len(cleaned_response) <= 50:
                    logger.info(f"AI generated response: {cleaned_response}")
                    return cleaned_response
                else:
                    logger.warning(f"AI response rejected after cleaning: '{cleaned_response}'")

            except Exception as ai_error:
                logger.error(f"Local AI error: {ai_error}")

        # Fallback to smart template responses
        response = generate_smart_response(prompt, profile_name)
        logger.info(f"Template response: {response}")
        return response

    except Exception as e:
        logger.error(f"Error in AI response generation: {e}")
        return generate_fallback_response(prompt, profile_name)

def clean_ai_response_v2(response, profile_name):
    """
    Improved AI response cleaning with stricter validation
    """
    import re

    if not response:
        return ""

    # Remove the profile name if it appears at the start
    if response.lower().startswith(profile_name.lower()):
        response = response[len(profile_name):].strip()
        if response.startswith(':'):
            response = response[1:].strip()

    # Remove common AI artifacts - more comprehensive list
    forbidden_patterns = [
        r"sei\s+\w+", r"rispondi\s+", r"genera\s+", r"crea\s+",
        r"messaggio\s+", r"utente\s*:", r"ragazza\s+italiana",
        r"anni\s+che", r"come\s+farebbe", r"naturale", r"spontaneo",
        r"ai\s*:", r"bot\s*:", r"assistant", r"esempio",
        r"una\s+volta\s+più", r"riprenderemo\s+", r"almeno\s+nove",
        r"persone\s+in", r"sono\s+con\s+almeno"
    ]

    for pattern in forbidden_patterns:
        response = re.sub(pattern, "", response, flags=re.IGNORECASE)

    # Clean formatting
    response = re.sub(r'["""\'`*_#\[\](){}]', '', response)
    response = re.sub(r'\s+', ' ', response)
    response = response.strip()

    # Split into sentences and find the best one
    sentences = re.split(r'[.!?]+', response)
    valid_sentences = []

    for sentence in sentences:
        sentence = sentence.strip()

        # Skip empty or very short sentences
        if len(sentence) < 2:
            continue

        # Skip sentences with forbidden words
        forbidden_words = ['sei', 'rispondi', 'genera', 'messaggio', 'utente', 'esempio', 'volta', 'riprenderemo', 'almeno', 'nove']
        if any(word in sentence.lower() for word in forbidden_words):
            continue

        # Check if sentence is reasonable length
        if 2 <= len(sentence) <= 30:
            valid_sentences.append(sentence)

    # Return the first valid sentence
    if valid_sentences:
        result = valid_sentences[0].strip()

        # Capitalize first letter
        if result and result[0].islower():
            result = result[0].upper() + result[1:]

        return result

    # If no valid sentences found, return empty to trigger fallback
    return ""

def clean_ai_response(response):
    """
    Legacy function - now uses improved v2
    """
    return clean_ai_response_v2(response, "")

def generate_smart_response(prompt, profile_name):
    """
    Generate natural responses using realistic conversation patterns with profile context
    """
    prompt_lower = prompt.lower().strip()

    # Load profile data for context-aware responses
    profile_data = load_profile_data(profile_name)

    # Sports questions - use profile data
    if any(word in prompt_lower for word in ['sport', 'fai sport', 'che sport', 'palestra', 'alleni']):
        if 'yoga' in profile_data.lower():
            return "Faccio yoga, mi rilassa"
        elif 'basket' in profile_data.lower():
            return "Gioco a basket all'università"
        elif 'tennis' in profile_data.lower():
            return "Gioco a tennis il weekend"
        elif 'crossfit' in profile_data.lower():
            return "Faccio crossfit, sei sportivo?"
        elif 'equitazione' in profile_data.lower():
            return "Vado a cavallo da bambina"
        elif 'danza' in profile_data.lower():
            return "Ballo danza moderna"
        elif 'arrampicata' in profile_data.lower():
            return "Mi piace l'arrampicata"
        else:
            return "Si mi piace muovermi"

    # Work/study questions - use profile data
    elif any(word in prompt_lower for word in ['lavoro', 'lavori', 'che lavoro', 'studio', 'studi', 'università']):
        if 'medicina' in profile_data.lower():
            return "Studio medicina, è tosto"
        elif 'psicologia' in profile_data.lower():
            return "Faccio psicologia, tu?"
        elif 'architettura' in profile_data.lower():
            return "Studio architettura"
        elif 'giurisprudenza' in profile_data.lower():
            return "Faccio giurisprudenza"
        elif 'comunicazione' in profile_data.lower():
            return "Studio comunicazione"
        elif 'traduttrice' in profile_data.lower():
            return "Sono traduttrice"
        else:
            return "Studio e lavoro, tu?"

    # Location questions - use profile data
    elif any(word in prompt_lower for word in ['dove', 'città', 'vivi', 'abiti', 'di dove']):
        if 'milano' in profile_data.lower():
            return "Vivo a Milano"
        elif 'roma' in profile_data.lower():
            return "Sono di Roma"
        elif 'napoli' in profile_data.lower():
            return "Vivo a Napoli"
        elif 'firenze' in profile_data.lower():
            return "Sono fiorentina"
        elif 'bologna' in profile_data.lower():
            return "Studio a Bologna"
        elif 'torino' in profile_data.lower():
            return "Vivo a Torino"
        elif 'palermo' in profile_data.lower():
            return "Sono siciliana"
        elif 'venezia' in profile_data.lower():
            return "Zona Venezia"
        elif 'verona' in profile_data.lower():
            return "Vivo a Verona"
        elif 'bari' in profile_data.lower():
            return "Sono pugliese"
        else:
            return "Nord Italia"

    # Greetings - more natural and varied
    elif any(word in prompt_lower for word in ['ciao', 'ehi', 'hey', 'salve', 'buongiorno', 'buonasera']):
        greetings = [
            "Ehi ciao",
            "Ciao tesoro",
            "Hey",
            "Ciao bello",
            "Salve!",
            "Ciao come stai?",
            "Ehi come va?"
        ]
        return random.choice(greetings)

    # How are you - more Italian and casual
    elif any(phrase in prompt_lower for phrase in ['come stai', 'come va', 'tutto bene', 'come state']):
        responses = [
            "Bene dai, e tu?",
            "Tutto ok, tu come stai?",
            "Benino, tu che fai?",
            "Non male, e tu?",
            "Bene bene, racconta tu",
            "Tutto a posto, tu?"
        ]
        return random.choice(responses)

    # Positive responses - more enthusiastic
    elif any(word in prompt_lower for word in ['bene', 'buono', 'ok', 'tutto ok', 'perfetto']):
        responses = [
            "Ah che bello!",
            "Perfetto allora",
            "Meno male!",
            "Bene così",
            "Grande! E ora che fai?",
            "Ottimo! Dimmi tutto"
        ]
        return random.choice(responses)

    # What are you doing - more casual Italian
    elif any(phrase in prompt_lower for phrase in ['cosa fai', 'che fai', 'come passi', 'cosa combini']):
        responses = [
            "Niente di che, e tu?",
            "Sto qui sul telefono",
            "Un po' di tutto, tu?",
            "Nulla di speciale",
            "Sto annoiandomi ahah",
            "Poco e niente"
        ]
        return random.choice(responses)

    # Work/study questions
    elif any(word in prompt_lower for word in ['lavoro', 'lavori', 'studio', 'studi', 'università', 'scuola']):
        responses = [
            "Meglio di no ahah",
            "Roba noiosa",
            "Preferisco non parlarne",
            "Niente di interessante",
            "Cose normali, tu?",
            "E tu che fai?"
        ]
        return random.choice(responses)

    # Age questions - playful responses
    elif any(word in prompt_lower for word in ['anni', 'età', 'vecchia', 'giovane']):
        responses = [
            "Ma che domande!",
            "Non si chiede mai",
            "Sono giovane basta così",
            "Abbastanza per te ahah",
            "E tu quanti ne hai?"
        ]
        return random.choice(responses)

    # Compliments - more varied reactions
    elif any(word in prompt_lower for word in ['bella', 'carina', 'stupenda', 'fantastica', 'sexy']):
        responses = [
            "Ahah grazie",
            "Che carino",
            "Sei dolce",
            "Troppo gentile",
            "Ma va",
            "Grazie bello"
        ]
        return random.choice(responses)

    # Location questions
    elif any(word in prompt_lower for word in ['dove', 'città', 'vivi', 'abiti']):
        responses = [
            "Nord Italia",
            "Da queste parti",
            "In giro per l'Italia",
            "E tu di dove sei?",
            "Non lontano da te"
        ]
        return random.choice(responses)

    # Questions back to user
    elif '?' in prompt:
        responses = [
            "Mah non so",
            "Dipende",
            "Forse",
            "E tu che dici?",
            "Boh, tu?",
            "Non ci ho mai pensato"
        ]
        return random.choice(responses)

    # General conversation - more natural
    else:
        general_responses = [
            "Ah ok",
            "Capisco",
            "Interessante",
            "E poi?",
            "Dimmi tutto",
            "Racconta",
            "Davvero?",
            "Non ci credo",
            "Che figata",
            "E tu?"
        ]
        return random.choice(general_responses)

def generate_fallback_response(prompt, profile_name):
    """
    Generate simple fallback responses when other systems fail
    """
    fallback_responses = [
        "Interessante",
        "Davvero?",
        "Capisco",
        "E tu?",
        "Dimmi di più"
    ]
    return random.choice(fallback_responses)

def can_user_send_message(user_id):
    """
    Check if user can send a message (has free messages left or credits)
    """
    try:
        unique_id, credits, city, free_messages_used = get_or_create_user(user_id)

        # Check if user has free messages left
        if free_messages_used < FREE_MESSAGES_LIMIT:
            return True, "free"

        # Check if user has enough credits
        if credits >= CREDITS_PER_MESSAGE:
            return True, "credits"

        return False, "no_credits"
    except Exception as e:
        logger.error(f"Error checking user message permissions: {e}")
        return False, "error"

def consume_user_message(user_id):
    """
    Consume a free message or credits when user sends a message
    """
    try:
        unique_id, credits, city, free_messages_used = get_or_create_user(user_id)

        # Use free message first
        if free_messages_used < FREE_MESSAGES_LIMIT:
            save_user_to_database(user_id, unique_id, credits, city, free_messages_used + 1)
            return True, "free_message_used"

        # Use credits
        if credits >= CREDITS_PER_MESSAGE:
            save_user_to_database(user_id, unique_id, credits - CREDITS_PER_MESSAGE, city, free_messages_used)
            return True, "credits_used"

        return False, "insufficient_credits"
    except Exception as e:
        logger.error(f"Error consuming user message: {e}")
        return False, "error"

def send_random_profile(chat_id, user_city, user_id):
    """
    Send a random fake profile to the user and start AI chat
    """
    try:
        # First, immediately end any existing chat to stop AI processing
        if user_id in user_chat_states:
            user_chat_states[user_id]['in_chat'] = False
            logger.info(f"User {user_id} previous chat terminated for new chat")
            time.sleep(0.5)  # Brief delay to ensure processing stops

        # Select random profile
        profile = random.choice(FAKE_PROFILES)

        # Initialize new chat state
        user_chat_states[user_id] = {
            'in_chat': True,
            'messages_sent': 0,
            'current_profile': profile,
            'conversation_history': [],
            'conversation_stats': {
                'total_messages': 0,
                'topics_discussed': set(),
                'user_questions': 0,
                'conversation_start': time.time()
            }
        }
        
        logger.info(f"User {user_id} started new chat with profile: {profile['nome']}")

        # Create profile message
        profile_text = f"""👤 {profile['nome']}
🎂 {profile['eta']} anni
📍 {user_city}"""

        # Create chat keyboard
        keyboard = create_chat_keyboard()

        # Send photo with profile info
        bot.send_photo(
            chat_id=chat_id,
            photo=profile['foto'],
            caption=profile_text,
            reply_markup=keyboard
        )

        # Send AI greeting message
        greeting = query_local_ai("Ciao", profile['nome'])
        bot.send_message(chat_id, f"💬 {profile['nome']}: {greeting}")

    except Exception as e:
        logger.error(f"Error sending random profile to {chat_id}: {e}")

@bot.message_handler(func=lambda message: message.text == BUTTONS["new_chat"])
def handle_new_chat_message(message):
    """
    Handle new chat button from keyboard - send random fake profile
    """
    user_id = message.from_user.id
    chat_id = message.chat.id
    logger.info(f"User {user_id} clicked new chat button")

    try:
        if check_channel_membership(user_id):
            # Get user's city
            unique_id, credits, city, free_messages_used = get_or_create_user(user_id)

            if city == "non selezionata":
                bot.send_message(chat_id, "❌ Prima devi selezionare la tua città dal profilo!")
                return

            # Send random profile and start AI chat
            send_random_profile(chat_id, city, user_id)
        else:
            send_subscription_prompt(chat_id)
    except Exception as e:
        logger.error(f"Error handling new chat message for user {user_id}: {e}")

@bot.message_handler(func=lambda message: message.text == "🔄 Nuovo Utente")
def handle_new_user_message(message):
    """
    Handle new user button - send another random profile
    """
    user_id = message.from_user.id
    chat_id = message.chat.id
    logger.info(f"User {user_id} clicked new user button")

    try:
        if check_channel_membership(user_id):
            # Get user's city
            unique_id, credits, city, free_messages_used = get_or_create_user(user_id)

            # Send another random profile and start new AI chat
            send_random_profile(chat_id, city, user_id)
        else:
            send_subscription_prompt(chat_id)
    except Exception as e:
        logger.error(f"Error handling new user message for user {user_id}: {e}")

@bot.message_handler(func=lambda message: message.text == "❌ Termina Chat")
def handle_end_chat_message(message):
    """
    Handle end chat button - return to main menu
    """
    user_id = message.from_user.id
    chat_id = message.chat.id
    logger.info(f"User {user_id} clicked end chat button")

    try:
        if check_channel_membership(user_id):
            # Immediately set chat state to false to stop any ongoing AI processing
            if user_id in user_chat_states:
                user_chat_states[user_id]['in_chat'] = False
                logger.info(f"User {user_id} chat state set to inactive")
                
            # Small delay to ensure any ongoing AI processing stops
            time.sleep(0.5)
            
            # Now completely remove chat state
            if user_id in user_chat_states:
                del user_chat_states[user_id]
                logger.info(f"User {user_id} chat state deleted")

            # Send main menu back
            send_welcome_message(chat_id)
        else:
            send_subscription_prompt(chat_id)
    except Exception as e:
        logger.error(f"Error handling end chat message for user {user_id}: {e}")

@bot.message_handler(func=lambda message: message.text == BUTTONS["profile"])
def handle_profile_message(message):
    """
    Handle profile button from keyboard - show user profile
    """
    user_id = message.from_user.id
    chat_id = message.chat.id
    logger.info(f"User {user_id} clicked profile button")

    try:
        if check_channel_membership(user_id):
            # Get or create user profile
            unique_id, credits, city, free_messages_used = get_or_create_user(user_id)

            free_messages_left = max(0, FREE_MESSAGES_LIMIT - free_messages_used)

            # Create profile message
            profile_text = f"""👤 Nome Utente: {unique_id}
🪙 Crediti: {credits} crediti
📍 Citta': {city}

Selezionare se si vogliono trovare persone della propria citta'"""

            # Create inline keyboard with buy credits and optionally select city button
            keyboard = types.InlineKeyboardMarkup()
            buy_credits_btn = types.InlineKeyboardButton(
                text="💰 Acquista Crediti",
                callback_data="show_pricing"
            )
            keyboard.add(buy_credits_btn)

            # Only show select city button if city is not set
            if city == "non selezionata":
                select_city_btn = types.InlineKeyboardButton(
                    text="📍 Seleziona Citta'",
                    callback_data="select_city"
                )
                keyboard.add(select_city_btn)

            bot.send_message(
                chat_id=chat_id,
                text=profile_text,
                reply_markup=keyboard
            )
        else:
            send_subscription_prompt(chat_id)
    except Exception as e:
        logger.error(f"Error handling profile message for user {user_id}: {e}")

@bot.message_handler(func=lambda message: message.text and not message.text.startswith('/') and message.from_user.id in user_chat_states and user_chat_states[message.from_user.id]['in_chat'])
def handle_all_messages(message):
    """
    Handle all text messages - AI chat only (not commands or buttons)
    """
    user_id = message.from_user.id
    chat_id = message.chat.id
    text = message.text

    # Skip if message is a button command
    if text in [BUTTONS["new_chat"], BUTTONS["profile"], BUTTONS["buy_credits"], "🔄 Nuovo Utente", "❌ Termina Chat"]:
        return

    logger.info(f"User {user_id} sent chat message: {text}")

    try:
        if not check_channel_membership(user_id):
            send_subscription_prompt(chat_id)
            return

        # Check if user can send message
        can_send, reason = can_user_send_message(user_id)

        if not can_send:
            if reason == "no_credits":
                # Send credits needed message
                bot.send_message(
                    chat_id,
                    "💔 Non hai abbastanza crediti per continuare la conversazione!\n\n"
                    "🪙 Acquista crediti per continuare a chattare."
                )
                send_pricing_menu(chat_id)
                return
            else:
                bot.send_message(chat_id, "❌ Errore durante il controllo dei crediti.")
                return

        # Consume message (free or credits)
        consumed, consumption_type = consume_user_message(user_id)

        if not consumed:
            bot.send_message(chat_id, "❌ Errore durante l'elaborazione del messaggio.")
            return

        # Get current profile and conversation history
        current_profile = user_chat_states[user_id]['current_profile']
        conversation_history = user_chat_states[user_id].get('conversation_history', [])

        # Check if user is still in chat before processing (prevent race conditions)
        if user_id not in user_chat_states or not user_chat_states[user_id]['in_chat']:
            logger.info(f"User {user_id} is no longer in chat, aborting AI response")
            return

        # Send typing indicator
        bot.send_chat_action(chat_id, 'typing')

        # Small delay to make it more realistic
        time.sleep(random.uniform(1, 3))

        # Check again if user is still in chat after delay
        if user_id not in user_chat_states or not user_chat_states[user_id]['in_chat']:
            logger.info(f"User {user_id} left chat during processing, aborting AI response")
            return

        # Get AI response with conversation context
        ai_response = query_local_ai(text, current_profile['nome'], conversation_history)

        # Final check if user is still in chat before sending response
        if user_id not in user_chat_states or not user_chat_states[user_id]['in_chat']:
            logger.info(f"User {user_id} left chat before AI response, not sending message")
            return

        # Send AI response (only one message)
        if ai_response and len(ai_response.strip()) > 0:
            bot.send_message(chat_id, f"💬 {current_profile['nome']}: {ai_response}")

            # Update conversation history only if user still in chat
            if user_id in user_chat_states and user_chat_states[user_id]['in_chat']:
                conversation_history.append(f"Tu: {text}")
                conversation_history.append(f"{current_profile['nome']}: {ai_response}")

                # Keep only last 10 messages to avoid memory issues
                if len(conversation_history) > 10:
                    conversation_history = conversation_history[-10:]

                user_chat_states[user_id]['conversation_history'] = conversation_history
        else:
            # Fallback if AI response is empty
            fallback = generate_fallback_response(text, current_profile['nome'])
            bot.send_message(chat_id, f"💬 {current_profile['nome']}: {fallback}")

            # Update conversation history with fallback only if user still in chat
            if user_id in user_chat_states and user_chat_states[user_id]['in_chat']:
                conversation_history.append(f"Tu: {text}")
                conversation_history.append(f"{current_profile['nome']}: {fallback}")
                user_chat_states[user_id]['conversation_history'] = conversation_history

        # Update message count and improve conversation tracking
        user_chat_states[user_id]['messages_sent'] += 1

        # Track conversation statistics for better context
        if 'conversation_stats' not in user_chat_states[user_id]:
            user_chat_states[user_id]['conversation_stats'] = {
                'total_messages': 0,
                'topics_discussed': set(),
                'user_questions': 0,
                'conversation_start': time.time()
            }

        stats = user_chat_states[user_id]['conversation_stats']
        stats['total_messages'] += 1

        # Count user questions for engagement tracking
        if '?' in text:
            stats['user_questions'] += 1

        logger.info(f"AI responded to user {user_id}, consumption: {consumption_type}")

    except Exception as e:
        logger.error(f"Error handling chat message from user {user_id}: {e}")

@bot.message_handler(func=lambda message: message.text == BUTTONS["buy_credits"])
def handle_buy_credits_message(message):
    """
    Handle buy credits button from keyboard - show pricing plans
    """
    user_id = message.from_user.id
    chat_id = message.chat.id
    logger.info(f"User {user_id} clicked buy credits button")

    try:
        if check_channel_membership(user_id):
            send_pricing_menu(chat_id)
        else:
            send_subscription_prompt(chat_id)
    except Exception as e:
        logger.error(f"Error handling buy credits message for user {user_id}: {e}")

@bot.message_handler(commands=['ricarica'])
def handle_recharge_command(message):
    """
    Handle /ricarica command - Admin only
    Usage: /ricarica <amount> <unique_id>
    """
    user_id = message.from_user.id
    chat_id = message.chat.id

    logger.info(f"User {user_id} used /ricarica command")

    try:
        if not is_admin(user_id):
            bot.send_message(chat_id, "❌ Non hai i permessi per usare questo comando.")
            return

        # Parse command arguments
        command_parts = message.text.split()
        if len(command_parts) != 3:
            bot.send_message(chat_id, "❌ Uso corretto: /ricarica <quantità> <codice_univoco>")
            return

        try:
            amount = int(command_parts[1])
            unique_id = command_parts[2].upper()
        except ValueError:
            bot.send_message(chat_id, "❌ La quantità deve essere un numero valido.")
            return

        if amount < 0:
            bot.send_message(chat_id, "❌ La quantità non può essere negativa.")
            return

        # Find user by unique ID
        target_telegram_id, current_credits, current_city = find_user_by_unique_id(unique_id)

        if target_telegram_id is None or current_credits is None:
            bot.send_message(chat_id, f"❌ Utente con codice {unique_id} non trovato.")
            return

        # Get current free messages used
        _, _, _, free_messages_used = get_or_create_user(target_telegram_id)

        # Set total credits (not add)
        new_credits = amount
        save_user_to_database(target_telegram_id, unique_id, new_credits, current_city, free_messages_used)

        # Confirm to admin
        bot.send_message(
            chat_id,
            f"✅ {new_credits} crediti ricaricati a {unique_id}"
        )

        # Notify the user about credit change
        try:
            bot.send_message(
                target_telegram_id,
                f"✅ {new_credits} crediti caricati"
            )
        except Exception as notify_error:
            logger.error(f"Could not notify user {target_telegram_id}: {notify_error}")
            bot.send_message(chat_id, "⚠️ Crediti aggiunti ma impossibile notificare l'utente.")

    except Exception as e:
        logger.error(f"Error in /ricarica command: {e}")
        bot.send_message(chat_id, "❌ Errore durante l'esecuzione del comando.")

@bot.message_handler(commands=['info'])
def handle_info_command(message):
    """
    Handle /info command - Admin only
    Usage: /info <unique_id>
    """
    user_id = message.from_user.id
    chat_id = message.chat.id

    logger.info(f"User {user_id} used /info command")

    try:
        if not is_admin(user_id):
            bot.send_message(chat_id, "❌ Non hai i permessi per usare questo comando.")
            return

        # Parse command arguments
        command_parts = message.text.split()
        if len(command_parts) != 2:
            bot.send_message(chat_id, "❌ Uso corretto: /info <codice_univoco>")
            return

        unique_id = command_parts[1].upper()

        # Find user by unique ID
        target_telegram_id, credits, city = find_user_by_unique_id(unique_id)

        if target_telegram_id is None:
            bot.send_message(chat_id, f"❌ Utente con codice {unique_id} non trovato.")
            return

        # Send user info
        info_text = f"🔢 Codice Utente: {unique_id}\n🪙 Crediti: {credits}\n📍 Città: {city}"
        bot.send_message(chat_id, info_text)

    except Exception as e:
        logger.error(f"Error in /info command: {e}")
        bot.send_message(chat_id, "❌ Errore durante l'esecuzione del comando.")

@bot.chat_join_request_handler()
def handle_join_request(join_request):
    """
    Automatically approve join requests to the channel
    """
    try:
        chat_id = join_request.chat.id
        user_id = join_request.from_user.id

        # Only handle requests for our specific channel
        if chat_id == CHANNEL_ID:
            logger.info(f"Auto-approving join request from user {user_id}")
            bot.approve_chat_join_request(chat_id, user_id)
    except Exception as e:
        logger.error(f"Error approving join request: {e}")

def main():
    """
    Main function to start the bot
    """
    logger.info("Starting Telegram bot...")

    try:
        # Test bot token by getting bot info
        bot_info = bot.get_me()
        logger.info(f"Bot started successfully: @{bot_info.username}")

        # Start polling for messages
        bot.infinity_polling(
            timeout=60,
            long_polling_timeout=60,
            none_stop=True
        )
    except Exception as e:
        logger.error(f"Error starting bot: {e}")
        raise

if __name__ == "__main__":
    main()