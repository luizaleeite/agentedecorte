"""
Agente de Corte Viral — gera clipes de redes sociais a partir de vídeos longos.
Pipeline: Transcrição (Whisper) → Análise (Claude) → Corte + Legenda (FFmpeg)
"""

import os
import json
import subprocess
import tempfile
import textwrap
from pathlib import Path
from dataclasses import dataclass

import whisper
import anthropic
import ffmpeg
from PIL import Image, ImageDraw, ImageFont
import numpy as np


# ──────────────────────────────────────────────
# Configurações globais
# ──────────────────────────────────────────────

ANTHROPIC_API_KEY = os.environ.get("ANTHROPIC_API_KEY", "")
WHISPER_MODEL = "medium"          # "small" é mais rápido; "large" é mais preciso
OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(exist_ok=True)


# ──────────────────────────────────────────────
# Estruturas de dados
# ──────────────────────────────────────────────

@dataclass
class Trecho:
    inicio: float          # segundos
    fim: float             # segundos
    titulo_hook: str       # gancho em texto curto (para overlay)
    justificativa: str     # por que esse trecho é viral
    cta: str               # call-to-action final (ex: "Assista completo no YouTube")
    score: int             # 1-10, pontuação de viralidade estimada

@dataclass
class ResultadoCorte:
    video_path: str
    thumbnail_path: str
    descricao: str
    hashtags: str
    trecho: Trecho


# ──────────────────────────────────────────────
# 1. TRANSCRIÇÃO com Whisper
# ──────────────────────────────────────────────

def transcrever_video(caminho_video: str, callback=None) -> dict:
    """
    Transcreve o vídeo usando Whisper com timestamps por palavra.
    Retorna dict com 'segments' e 'text'.
    """
    if callback:
        callback("Carregando modelo Whisper...")

    model = whisper.load_model(WHISPER_MODEL)

    if callback:
        callback("Transcrevendo o áudio (isso pode levar 1-2 minutos)...")

    resultado = model.transcribe(
        caminho_video,
        language="pt",
        word_timestamps=True,
        verbose=False,
    )

    return resultado


def formatar_transcricao_com_timestamps(resultado_whisper: dict) -> str:
    """
    Formata a transcrição com timestamps para enviar ao Claude.
    Formato: [00:00 - 00:15] Texto do segmento...
    """
    linhas = []
    for seg in resultado_whisper["segments"]:
        inicio = formatar_tempo(seg["start"])
        fim = formatar_tempo(seg["end"])
        texto = seg["text"].strip()
        linhas.append(f"[{inicio} - {fim}] {texto}")
    return "\n".join(linhas)


def formatar_tempo(segundos: float) -> str:
    m = int(segundos // 60)
    s = int(segundos % 60)
    return f"{m:02d}:{s:02d}"


# ──────────────────────────────────────────────
# 2. ANÁLISE com Claude
# ──────────────────────────────────────────────

PROMPT_SISTEMA = """Você é um especialista em criação de conteúdo viral para redes sociais brasileiras 
(Instagram Reels, TikTok, YouTube Shorts). Sua função é analisar transcrições de vídeos e identificar 
os melhores trechos para criar clipes curtos que façam as pessoas pararem o scroll e clicarem para 
assistir o vídeo completo no YouTube.

Você entende profundamente de gatilhos psicológicos: curiosidade, surpresa, controvérsia, emoção, 
humor, identificação. Você sabe que o gancho nos primeiros 2 segundos define tudo.

Responda SEMPRE em JSON válido, sem texto fora do JSON."""

PROMPT_ANALISE = """Analise a transcrição abaixo de um vídeo em português com duração de aproximadamente {duracao} minutos.

TRANSCRIÇÃO COM TIMESTAMPS:
{transcricao}

Identifique os 3 melhores trechos para virar um Reel/Short viral de 30-60 segundos.

Critérios de seleção:
- Começa com uma frase de impacto (gancho) que prende atenção em 2 segundos
- Gera curiosidade sobre o que vem depois (incompleto, deixa em aberto)
- Tem momento emocional forte: surpresa, polêmica, revelação, humor ou identificação
- Faz sentido mesmo sem contexto (standalone)
- Termina num ponto que deixa a pessoa querendo mais

Para cada trecho, gere:
- titulo_hook: frase curta impactante (máx 8 palavras) para aparecer em overlay no vídeo
- cta: call-to-action personalizado para o final do clipe (ex: "Você não vai acreditar no que acontece no final — link na bio")

Responda APENAS com este JSON:
{{
  "trechos": [
    {{
      "inicio": 45.2,
      "fim": 98.7,
      "titulo_hook": "Isso mudou tudo na minha vida",
      "justificativa": "Explicação de por que esse trecho vai viralizar",
      "cta": "Call-to-action personalizado para o final",
      "score": 9
    }}
  ],
  "descricao_post": "Descrição completa para o post nas redes sociais (2-3 parágrafos engajantes)",
  "hashtags": "#hashtag1 #hashtag2 #hashtag3 (15-20 hashtags relevantes)"
}}"""


def analisar_com_claude(transcricao: str, duracao_min: float, callback=None) -> tuple[list[Trecho], str, str]:
    """
    Envia a transcrição ao Claude e recebe os melhores trechos identificados.
    Retorna (lista de Trechos, descricao, hashtags).
    """
    if callback:
        callback("Analisando o conteúdo com IA...")

    client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)

    prompt = PROMPT_ANALISE.format(
        duracao=f"{duracao_min:.0f}",
        transcricao=transcricao,
    )

    resposta = client.messages.create(
        model="claude-opus-4-5",
        max_tokens=2000,
        system=PROMPT_SISTEMA,
        messages=[{"role": "user", "content": prompt}],
    )

    raw = resposta.content[0].text.strip()

    # Remove possíveis markdown fences
    if raw.startswith("```"):
        raw = raw.split("```")[1]
        if raw.startswith("json"):
            raw = raw[4:]
    raw = raw.strip()

    dados = json.loads(raw)

    trechos = []
    for t in dados["trechos"]:
        trechos.append(Trecho(
            inicio=float(t["inicio"]),
            fim=float(t["fim"]),
            titulo_hook=t["titulo_hook"],
            justificativa=t["justificativa"],
            cta=t["cta"],
            score=int(t["score"]),
        ))

    # Ordena por score decrescente
    trechos.sort(key=lambda x: x.score, reverse=True)

    return trechos, dados["descricao_post"], dados["hashtags"]


# ──────────────────────────────────────────────
# 3. CORTE + LEGENDA + OVERLAY com FFmpeg
# ──────────────────────────────────────────────

def gerar_arquivo_legenda(segmentos_whisper: list, inicio: float, fim: float, caminho_srt: str):
    """
    Gera arquivo .srt com legendas sincronizadas para o trecho selecionado.
    Filtra apenas os segmentos dentro do intervalo inicio-fim.
    """
    linhas = []
    contador = 1

    for seg in segmentos_whisper:
        seg_start = seg["start"]
        seg_end = seg["end"]

        # Ignora segmentos fora do trecho
        if seg_end < inicio or seg_start > fim:
            continue

        # Ajusta timestamps relativos ao início do clipe
        t_start = max(seg_start - inicio, 0)
        t_end = min(seg_end - inicio, fim - inicio)

        texto = seg["text"].strip()
        if not texto:
            continue

        # Quebra texto longo em linhas de ~40 chars
        linhas_texto = textwrap.wrap(texto, width=40)
        texto_formatado = "\n".join(linhas_texto)

        linhas.append(str(contador))
        linhas.append(f"{srt_time(t_start)} --> {srt_time(t_end)}")
        linhas.append(texto_formatado)
        linhas.append("")
        contador += 1

    with open(caminho_srt, "w", encoding="utf-8") as f:
        f.write("\n".join(linhas))


def srt_time(segundos: float) -> str:
    h = int(segundos // 3600)
    m = int((segundos % 3600) // 60)
    s = int(segundos % 60)
    ms = int((segundos % 1) * 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def gerar_corte(
    caminho_video: str,
    trecho: Trecho,
    segmentos_whisper: list,
    nome_saida: str,
    callback=None,
) -> str:
    """
    Gera o vídeo final:
    - Corta o trecho
    - Converte para 9:16 (vertical) com blur nas bordas
    - Adiciona legenda animada queimada no vídeo
    - Adiciona overlay com titulo_hook no início
    - Adiciona CTA no final (últimos 3 segundos)

    Retorna o caminho do vídeo gerado.
    """
    if callback:
        callback("Cortando e editando o vídeo...")

    duracao_trecho = trecho.fim - trecho.inicio
    caminho_saida = str(OUTPUT_DIR / f"{nome_saida}.mp4")
    caminho_srt = str(OUTPUT_DIR / f"{nome_saida}.srt")
    caminho_temp = str(OUTPUT_DIR / f"{nome_saida}_temp.mp4")

    # Gera o arquivo de legenda
    gerar_arquivo_legenda(segmentos_whisper, trecho.inicio, trecho.fim, caminho_srt)

    # ── Passo 1: Cortar o trecho e converter para 9:16 com blur ──
    # Resolução alvo: 1080x1920 (9:16)
    largura_alvo = 1080
    altura_alvo = 1920

    filter_vertical = (
        f"[0:v]scale={largura_alvo}:{altura_alvo}:force_original_aspect_ratio=increase,"
        f"crop={largura_alvo}:{altura_alvo},boxblur=20:5[bg];"
        f"[0:v]scale={largura_alvo}:-2[fg];"
        f"[bg][fg]overlay=(W-w)/2:(H-h)/2[v]"
    )

    # ── Passo 2: Legenda estilo TikTok (fonte grande, centralizada, com sombra) ──
    # Usa subtitles filter com ASS style embutido
    ass_style = (
        "FontName=Arial,FontSize=22,PrimaryColour=&H00FFFFFF,"
        "OutlineColour=&H00000000,BackColour=&H80000000,"
        "Outline=2,Shadow=1,Alignment=2,MarginV=80"
    )

    # ── Passo 3: Overlay do hook nos primeiros 3 segundos ──
    hook_text = trecho.titulo_hook.replace("'", "\\'").replace(":", "\\:")
    cta_text = trecho.cta.replace("'", "\\'").replace(":", "\\:")

    # drawtext para hook (aparece nos primeiros 4 segundos)
    hook_filter = (
        f"drawtext=text='{hook_text}'"
        f":fontsize=52:fontcolor=white:x=(w-text_w)/2:y=180"
        f":box=1:boxcolor=black@0.6:boxborderw=20"
        f":fontfile=/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
        f":enable='between(t,0,4)'"
        f":alpha='if(lt(t,0.5),t/0.5,if(gt(t,3.5),(4-t)/0.5,1))'"
    )

    # drawtext para CTA (aparece nos últimos 4 segundos)
    cta_filter = (
        f"drawtext=text='{cta_text}'"
        f":fontsize=32:fontcolor=yellow:x=(w-text_w)/2:y=(h-200)"
        f":box=1:boxcolor=black@0.7:boxborderw=16"
        f":fontfile=/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
        f":enable='gte(t,{duracao_trecho - 4})'"
        f":alpha='if(lt(t,{duracao_trecho - 3.5}),(t-{duracao_trecho-4})/0.5,1)'"
    )

    full_filter = f"{filter_vertical};[v]subtitles='{caminho_srt}':force_style='{ass_style}'[vs];[vs]{hook_filter}[vh];[vh]{cta_filter}[out]"

    cmd = [
        "ffmpeg", "-y",
        "-ss", str(trecho.inicio),
        "-i", caminho_video,
        "-t", str(duracao_trecho),
        "-filter_complex", full_filter,
        "-map", "[out]",
        "-map", "0:a",
        "-c:v", "libx264",
        "-preset", "fast",
        "-crf", "23",
        "-c:a", "aac",
        "-b:a", "192k",
        "-movflags", "+faststart",
        caminho_saida,
    ]

    resultado = subprocess.run(cmd, capture_output=True, text=True)
    if resultado.returncode != 0:
        # Fallback: versão mais simples sem filtros avançados
        if callback:
            callback("Usando modo simplificado de edição...")
        cmd_simples = [
            "ffmpeg", "-y",
            "-ss", str(trecho.inicio),
            "-i", caminho_video,
            "-t", str(duracao_trecho),
            "-vf", f"scale=1080:-2,pad=1080:1920:(ow-iw)/2:(oh-ih)/2:black,subtitles='{caminho_srt}'",
            "-c:v", "libx264",
            "-preset", "fast",
            "-crf", "23",
            "-c:a", "aac",
            "-b:a", "192k",
            caminho_saida,
        ]
        subprocess.run(cmd_simples, capture_output=True)

    return caminho_saida


def extrair_thumbnail(caminho_video: str, trecho: Trecho, nome_saida: str, callback=None) -> str:
    """
    Extrai o frame mais impactante do trecho para usar como thumbnail.
    Usa o frame a 30% do início do trecho (normalmente o mais expressivo).
    """
    if callback:
        callback("Extraindo thumbnail...")

    momento = trecho.inicio + (trecho.fim - trecho.inicio) * 0.3
    caminho_thumb = str(OUTPUT_DIR / f"{nome_saida}_thumb.jpg")

    cmd = [
        "ffmpeg", "-y",
        "-ss", str(momento),
        "-i", caminho_video,
        "-vframes", "1",
        "-vf", "scale=1080:1920:force_original_aspect_ratio=increase,crop=1080:1920",
        "-q:v", "2",
        caminho_thumb,
    ]
    subprocess.run(cmd, capture_output=True)
    return caminho_thumb


# ──────────────────────────────────────────────
# 4. PIPELINE PRINCIPAL
# ──────────────────────────────────────────────

def rodar_pipeline(
    caminho_video: str,
    indice_trecho: int = 0,
    callback=None,
) -> ResultadoCorte:
    """
    Executa o pipeline completo:
    1. Transcreve o vídeo
    2. Analisa com Claude
    3. Corta e edita o melhor trecho
    4. Extrai thumbnail
    5. Retorna o ResultadoCorte

    Args:
        caminho_video: caminho absoluto ou relativo do arquivo de vídeo
        indice_trecho: qual dos 3 trechos sugeridos usar (0 = melhor)
        callback: função(msg: str) para reportar progresso
    """
    video_path = Path(caminho_video)
    if not video_path.exists():
        raise FileNotFoundError(f"Vídeo não encontrado: {caminho_video}")

    nome_base = video_path.stem

    # Duração do vídeo
    probe = ffmpeg.probe(caminho_video)
    duracao_seg = float(probe["format"]["duration"])
    duracao_min = duracao_seg / 60

    # 1. Transcrição
    resultado_whisper = transcrever_video(caminho_video, callback)
    transcricao_formatada = formatar_transcricao_com_timestamps(resultado_whisper)

    # 2. Análise IA
    trechos, descricao, hashtags = analisar_com_claude(
        transcricao_formatada, duracao_min, callback
    )

    if not trechos:
        raise ValueError("Claude não retornou trechos válidos.")

    trecho_escolhido = trechos[min(indice_trecho, len(trechos) - 1)]

    # 3. Corte + edição
    nome_saida = f"{nome_base}_viral_{indice_trecho}"
    video_editado = gerar_corte(
        caminho_video,
        trecho_escolhido,
        resultado_whisper["segments"],
        nome_saida,
        callback,
    )

    # 4. Thumbnail
    thumbnail = extrair_thumbnail(caminho_video, trecho_escolhido, nome_saida, callback)

    if callback:
        callback("Pronto!")

    return ResultadoCorte(
        video_path=video_editado,
        thumbnail_path=thumbnail,
        descricao=descricao,
        hashtags=hashtags,
        trecho=trecho_escolhido,
    )


# ──────────────────────────────────────────────
# Execução direta (CLI)
# ──────────────────────────────────────────────

if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Uso: python agent.py <caminho_do_video.mp4>")
        sys.exit(1)

    def log(msg):
        print(f"[►] {msg}")

    resultado = rodar_pipeline(sys.argv[1], callback=log)

    print("\n✅ Corte gerado com sucesso!")
    print(f"   Vídeo : {resultado.video_path}")
    print(f"   Thumb : {resultado.thumbnail_path}")
    print(f"\n📝 Hook  : {resultado.trecho.titulo_hook}")
    print(f"🎯 Score : {resultado.trecho.score}/10")
    print(f"💬 CTA   : {resultado.trecho.cta}")
    print(f"\n📲 Descrição:\n{resultado.descricao}")
    print(f"\n#️⃣  Hashtags:\n{resultado.hashtags}")
