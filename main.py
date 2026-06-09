"""
MAIA — CRBS 2026 | WhatsApp Bot via Evolution API
Stack: FastAPI + OpenAI GPT-4o + Evolution API (QR code) + Redis
Hospedagem: Railway
"""

import os
import json
import asyncio
import random
import httpx
import re
from fastapi import FastAPI, Request
from fastapi.responses import PlainTextResponse
from openai import AsyncOpenAI
from datetime import datetime, timedelta
import redis.asyncio as aioredis
from dotenv import load_dotenv

load_dotenv()

app = FastAPI()

# ── Clientes ──────────────────────────────────────────────────
openai_client = AsyncOpenAI(api_key=os.environ["OPENAI_API_KEY"])
redis_client  = aioredis.from_url(os.environ["REDIS_URL"], decode_responses=True)

# ── Config Evolution API ──────────────────────────────────────
EVOLUTION_API_URL      = os.environ["EVOLUTION_API_URL"]       # ex: https://sua-evolution.up.railway.app
EVOLUTION_API_KEY      = os.environ["EVOLUTION_API_KEY"]       # chave definida por você
EVOLUTION_INSTANCE     = os.environ["EVOLUTION_INSTANCE"]      # nome da instância, ex: "maia-crbs"

# ── Config OpenAI ────────────────────────────────────────────
OPENAI_MODEL      = "gpt-4o"
TEMPERATURE       = 0.4
TOP_P             = 1.0
MAX_TOKENS        = 400
MAX_HISTORY       = 20        # mensagens no contexto

# ── Prompt ───────────────────────────────────────────────────
with open("prompt.txt", "r", encoding="utf-8") as f:
    SYSTEM_PROMPT = f.read()


# ════════════════════════════════════════════════════════════════
# WEBHOOK — recebe mensagens da Evolution API
# ════════════════════════════════════════════════════════════════
@app.post("/webhook")
async def receive_message(request: Request):
    body = await request.json()

    try:
        # Evolution API manda evento com "event" e "data"
        event = body.get("event", "")

        # Só processa mensagens recebidas
        if event not in ("messages.upsert", "MESSAGES_UPSERT"):
            return {"status": "ignored"}

        data = body.get("data", {})

        # Ignora mensagens enviadas pela própria Maia (fromMe)
        key = data.get("key", {})
        if key.get("fromMe", False):
            return {"status": "own_message"}

        # Ignora grupos
        remote_jid = key.get("remoteJid", "")
        if "@g.us" in remote_jid:
            return {"status": "group_ignored"}

        # Extrai número limpo (sem @s.whatsapp.net)
        phone = remote_jid.replace("@s.whatsapp.net", "")

        # Extrai texto da mensagem
        message = data.get("message", {})
        msg_type = data.get("messageType", "")

        if msg_type == "conversation":
            user_text = message.get("conversation", "")
        elif msg_type == "extendedTextMessage":
            user_text = message.get("extendedTextMessage", {}).get("text", "")
        elif msg_type == "audioMessage":
            user_text = "[El empresario envió un audio — registra como señal de alto engagement y responde en texto pidiendo que te cuente por escrito]"
        elif msg_type == "imageMessage":
            caption = message.get("imageMessage", {}).get("caption", "")
            user_text = f"[El empresario envió una imagen{'. Caption: ' + caption if caption else ''} — puede ser comprobante de pago. Pide que confirme.]"
        elif msg_type == "documentMessage":
            user_text = "[El empresario envió un documento — pide que envíe como imagen/screenshot para confirmar el pago.]"
        else:
            user_text = f"[Mensaje de tipo {msg_type}]"

        if not user_text:
            return {"status": "empty"}

        # Processa em background
        asyncio.create_task(process_message(phone, user_text))

    except Exception as e:
        print(f"[WEBHOOK ERROR] {e}")

    return {"status": "ok"}


# ════════════════════════════════════════════════════════════════
# PROCESSAMENTO
# ════════════════════════════════════════════════════════════════
async def process_message(phone: str, user_text: str):
    # Cancela follow-up pendente — lead respondeu
    await redis_client.delete(f"followup:{phone}")

    # Carrega histórico
    history = await load_history(phone)

    # Adiciona mensagem do lead
    history.append({"role": "user", "content": user_text})

    # Chama OpenAI
    response_text = await call_openai(history)

    # Salva histórico
    history.append({"role": "assistant", "content": response_text})
    await save_history(phone, history)

    # Envia com delay humano e mensagens quebradas
    await send_with_human_delay(phone, response_text)

    # Agenda follow-up 24h
    await schedule_followup(phone)


# ════════════════════════════════════════════════════════════════
# OPENAI
# ════════════════════════════════════════════════════════════════
async def call_openai(history: list) -> str:
    messages = [{"role": "system", "content": SYSTEM_PROMPT}] + history[-MAX_HISTORY:]
    response = await openai_client.chat.completions.create(
        model=OPENAI_MODEL,
        messages=messages,
        temperature=TEMPERATURE,
        top_p=TOP_P,
        max_tokens=MAX_TOKENS,
    )
    return response.choices[0].message.content.strip()


# ════════════════════════════════════════════════════════════════
# QUEBRA DE MENSAGEM + DELAY HUMANO
# ════════════════════════════════════════════════════════════════
def split_into_blocks(text: str) -> list[str]:
    """Divide a resposta em blocos para enviar como mensagens separadas."""
    # Remove tags de trigger internas [XXXX]
    text = re.sub(r'\[[\w_:]+\]', '', text).strip()

    # Divide por linha em branco (parágrafo)
    raw = [b.strip() for b in re.split(r'\n\s*\n', text) if b.strip()]

    blocks = []
    for block in raw:
        if len(block) > 300:
            # Bloco longo: divide por linha simples agrupando até 300 chars
            lines = [l.strip() for l in block.split('\n') if l.strip()]
            current = ""
            for line in lines:
                if len(current) + len(line) + 1 <= 300:
                    current = (current + "\n" + line).strip() if current else line
                else:
                    if current:
                        blocks.append(current)
                    current = line
            if current:
                blocks.append(current)
        else:
            blocks.append(block)

    return blocks if blocks else [text]


def calc_delay(text: str) -> float:
    """Delay em segundos proporcional ao tamanho do texto."""
    chars = len(text)
    if chars < 80:
        return random.uniform(3, 6)
    elif chars < 160:
        return random.uniform(6, 11)
    elif chars < 280:
        return random.uniform(11, 17)
    else:
        return random.uniform(17, 25)


async def send_with_human_delay(phone: str, response_text: str):
    """Envia blocos separados com delay simulando digitação humana."""
    blocks = split_into_blocks(response_text)

    for i, block in enumerate(blocks):
        delay = calc_delay(block)

        # Envia "digitando..." (presença) na Evolution API
        await send_presence(phone, "composing")
        await asyncio.sleep(delay)
        await send_presence(phone, "paused")

        # Envia mensagem
        await send_whatsapp_message(phone, block)

        # Pausa natural entre blocos
        if i < len(blocks) - 1:
            await asyncio.sleep(random.uniform(1.0, 2.5))


# ════════════════════════════════════════════════════════════════
# EVOLUTION API — ENVIO
# ════════════════════════════════════════════════════════════════
async def send_whatsapp_message(phone: str, text: str):
    """Envia mensagem via Evolution API."""
    url = f"{EVOLUTION_API_URL}/message/sendText/{EVOLUTION_INSTANCE}"
    headers = {
        "apikey": EVOLUTION_API_KEY,
        "Content-Type": "application/json",
    }
    payload = {
        "number": phone,
        "text": text,
        "delay": 0,  # delay já aplicado pelo nosso código
    }
    async with httpx.AsyncClient(timeout=15) as client:
        resp = await client.post(url, headers=headers, json=payload)
        if resp.status_code not in (200, 201):
            print(f"[SEND ERROR] {resp.status_code}: {resp.text}")


async def send_presence(phone: str, presence: str = "composing"):
    """Envia indicador de digitação via Evolution API."""
    url = f"{EVOLUTION_API_URL}/chat/sendPresence/{EVOLUTION_INSTANCE}"
    headers = {
        "apikey": EVOLUTION_API_KEY,
        "Content-Type": "application/json",
    }
    payload = {
        "number": phone,
        "options": { "presence": presence },  # composing | paused | available
    }
    try:
        async with httpx.AsyncClient(timeout=5) as client:
            await client.post(url, headers=headers, json=payload)
    except Exception:
        pass  # Presença não é crítica — ignora erros


# ════════════════════════════════════════════════════════════════
# HISTÓRICO (Redis)
# ════════════════════════════════════════════════════════════════
async def load_history(phone: str) -> list:
    raw = await redis_client.get(f"history:{phone}")
    return json.loads(raw) if raw else []


async def save_history(phone: str, history: list):
    trimmed = history[-MAX_HISTORY:]
    await redis_client.setex(
        f"history:{phone}",
        30 * 24 * 3600,  # 30 dias
        json.dumps(trimmed, ensure_ascii=False)
    )


# ════════════════════════════════════════════════════════════════
# FOLLOW-UP 24H
# ════════════════════════════════════════════════════════════════
async def schedule_followup(phone: str):
    count_raw = await redis_client.get(f"followup_count:{phone}")
    count = int(count_raw) if count_raw else 0
    data = {
        "phone": phone,
        "count": count,
        "scheduled_at": datetime.utcnow().isoformat(),
    }
    await redis_client.setex(f"followup:{phone}", 25 * 3600, json.dumps(data))


@app.get("/run-followups")
async def run_followups():
    """Chamado pelo cron job a cada hora."""
    keys = [k async for k in redis_client.scan_iter("followup:*")]
    dispatched = 0

    for key in keys:
        raw = await redis_client.get(key)
        if not raw:
            continue

        data = json.loads(raw)
        scheduled_at = datetime.fromisoformat(data["scheduled_at"])

        if datetime.utcnow() - scheduled_at < timedelta(hours=24):
            continue  # Ainda não passou 24h

        phone = data["phone"]
        count = data.get("count", 0)
        history = await load_history(phone)

        msg = get_followup_message(count, history)
        if not msg:
            await redis_client.delete(key)
            continue

        await send_with_human_delay(phone, msg)

        # Incrementa contador e reagenda
        await redis_client.setex(f"followup_count:{phone}", 90 * 24 * 3600, str(count + 1))
        new_data = {"phone": phone, "count": count + 1, "scheduled_at": datetime.utcnow().isoformat()}
        await redis_client.setex(f"followup:{phone}", 25 * 3600, json.dumps(new_data))

        history.append({"role": "assistant", "content": msg})
        await save_history(phone, history)
        dispatched += 1

    return {"dispatched": dispatched, "checked": len(keys)}


def get_followup_message(count: int, history: list) -> str | None:
    history_text = " ".join([m["content"] for m in history if m["role"] == "user"]).lower()
    has_faith = any(w in history_text for w in [
        "dios", "fe", "iglesia", "cristiano", "señor", "bendición", "propósito", "llamado"
    ])

    msgs = [
        # D+1
        "por tu perfil, creo que este Summit puede ser muy estratégico para ti.\n\nMás que un evento, el Platinum VIP es una sala de empresarios que entienden tu nivel: propósito, negocios y conexiones reales.\n\n¿Quieres que intente conseguirte todavía la condición especial que te ofrecí?\n\nLos 30 cupos para empresarios seleccionados se están agotando y después el precio sube.",
        # D+2
        "para empresarios en tu nivel, crecer también significa quedarse más solo.\n\nMás equipo, más presión, más decisiones — pero menos personas que entienden realmente lo que cargas.\n\nEl Summit fue creado para reunir empresarios que hablan ese mismo idioma.\n\n¿Quieres que intente mantenerte la condición especial?\n\nEsos 30 cupos ya se están agotando.",
        # D+3
        "una sola conexión correcta en el Summit puede valer más que un año entero de estrategia.\n\nEsas conexiones no ocurren en cualquier ambiente — ocurren cuando estás en la sala correcta, con empresarios de trayectoria, propósito y visión de crecimiento.\n\n¿Quieres que intente conseguirte todavía el acceso especial antes de que el precio suba?",
        # D+4
        "a tu nivel, el mayor problema ya no es la falta de información.\n\nEs la falta de las personas correctas alrededor.\n\nPor eso el Platinum VIP puede ser ideal para ti — empresarios que entienden tu nivel y propósito.\n\n¿Quieres que intente conseguirte la condición especial antes de que suba el precio?",
        # D+5
        "muchos empresarios grandes crecieron más rápido que su círculo.\n\nHoy tienen empresa, equipo y responsabilidad — pero no siempre tienen pares con quienes hablar de decisiones grandes y propósito.\n\n¿Quieres que intente conseguirte todavía la condición especial?",
        # D+6 — adapta por fé
        "¿cuándo fue la última vez que hablaste de tu empresa con alguien que entiende tanto los negocios como tu fe?\n\nEl Platinum VIP del Summit es exactamente esa sala.\n\n¿Quieres que intente mantenerte la condición especial?\n\nLos 30 cupos ya se están agotando." if has_faith else
        "cuando tienes equipo y responsabilidad, ya no puedes hablar de tus decisiones con cualquiera.\n\nNecesitas estar en una sala con empresarios que entienden el peso de liderar sin desconectarte de tu propósito.\n\n¿Quieres que intente conseguirte todavía la condición especial?\n\nLos 30 cupos se están agotando.",
        # D+7 — cierre
        "última vez que te escribo sobre esto — no quiero ser insistente.\n\nSi el momento no es el correcto, lo entiendo completamente.\n\nPero si hay alguna duda que te impidió avanzar, con gusto la resuelvo ahora.\n\nQue te vaya muy bien en tus proyectos.",
    ]

    if count < len(msgs):
        return msgs[count]

    # Após D+7 continua em loop com variações
    extended = [
        "por tu perfil empresarial, creo que el Summit 2026 sigue siendo una oportunidad real para ti.\n\nLa condición especial de US$797 todavía está disponible — pero los cupos se están completando.\n\n¿Hay algo que pueda aclarar para que puedas decidir?",
        "los empresarios que más crecieron este año tienen algo en común: invirtieron en estar en los ambientes correctos.\n\nEl Platinum VIP del Summit es ese ambiente.\n\n¿Quieres que intente mantenerte el acceso especial?",
    ]
    return extended[count % len(extended)]


# ════════════════════════════════════════════════════════════════
# PARAR FOLLOW-UP MANUALMENTE
# ════════════════════════════════════════════════════════════════
@app.delete("/followup/{phone}")
async def stop_followup(phone: str):
    await redis_client.delete(f"followup:{phone}")
    await redis_client.delete(f"followup_count:{phone}")
    return {"status": "stopped", "phone": phone}


# ════════════════════════════════════════════════════════════════
# HEALTH CHECK
# ════════════════════════════════════════════════════════════════
@app.get("/")
async def health():
    return {"status": "Maia online", "model": OPENAI_MODEL, "instance": EVOLUTION_INSTANCE}


# ════════════════════════════════════════════════════════════════
# SETUP INICIAL DA INSTÂNCIA (chama uma vez para criar)
# ════════════════════════════════════════════════════════════════
@app.get("/setup")
async def setup_instance():
    """
    Cria a instância na Evolution API e retorna o QR code para escanear.
    Chama este endpoint UMA VEZ após o deploy.
    """
    url = f"{EVOLUTION_API_URL}/instance/create"
    headers = {"apikey": EVOLUTION_API_KEY, "Content-Type": "application/json"}
    payload = {
        "instanceName": EVOLUTION_INSTANCE,
        "qrcode": True,
        "integration": "WHATSAPP-BAILEYS",
        "webhook": {
            "url": os.environ.get("BOT_WEBHOOK_URL", "") + "/webhook",
            "byEvents": True,
            "base64": False,
            "events": ["MESSAGES_UPSERT"],
        }
    }
    async with httpx.AsyncClient(timeout=30) as client:
        resp = await client.post(url, headers=headers, json=payload)
        return resp.json()


@app.get("/qrcode")
async def get_qrcode():
    """Retorna o QR code para conectar o WhatsApp. Chama se precisar reconectar."""
    url = f"{EVOLUTION_API_URL}/instance/connect/{EVOLUTION_INSTANCE}"
    headers = {"apikey": EVOLUTION_API_KEY}
    async with httpx.AsyncClient(timeout=15) as client:
        resp = await client.get(url, headers=headers)
        return resp.json()


@app.get("/status")
async def instance_status():
    """Verifica se o WhatsApp está conectado."""
    url = f"{EVOLUTION_API_URL}/instance/connectionState/{EVOLUTION_INSTANCE}"
    headers = {"apikey": EVOLUTION_API_KEY}
    async with httpx.AsyncClient(timeout=10) as client:
        resp = await client.get(url, headers=headers)
        return resp.json()
