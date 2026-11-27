# AI generativa per l'analisi dei commenti · laboratori

Materiale dei laboratori pratici del corso. Tutti i notebook si aprono in **Google Colab** e scaricano da soli i dati da questo repository.

| Giorno | Laboratorio | Apri |
|---|---|---|
| 27/11 | **Analisi di sentiment e topic**: con Gemini analizziamo i commenti degli studenti (sentiment, topic, parole chiave), confrontiamo prompt diversi, validiamo il modello con etichette umane, usiamo gli embedding e chiudiamo con un mini-progetto | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/cruleon/unisal26/blob/main/analisi_sentiment_topic_colab.ipynb) |
| 28/11 | **Un agente conversazionale sui commenti**: costruiamo a mano, un pezzo alla volta, un assistente che risponde in linguaggio naturale usando dei tool (function calling, ciclo dell'agente, guardrail, interfaccia chat, test) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/cruleon/unisal26/blob/main/agente_commenti_colab.ipynb) |
| 28/11 | **Lo stesso agente con Google ADK**: rifacciamo l'assistente con l'*Agent Development Kit* di Google (`Agent`, `Runner`, sessioni, callback per i guardrail, conferma dei tool, `adk web`) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/cruleon/unisal26/blob/main/agente_commenti_adk_colab.ipynb) |

## Come si usa

1. Clicca il pulsante **Open in Colab** del laboratorio.
2. Esegui le celle dall'alto verso il basso. I dati vengono scaricati da questo repository: non devi caricare nulla.
3. Serve una chiave API personale di Google, da creare su [Google AI Studio](https://aistudio.google.com/apikey).
   Puoi salvarla nei *Secrets* di Colab (icona 🔑) con il nome `GEMINI_API_KEY`. **Non scriverla mai nel codice.**

## L'agente ADK sul tuo computer

La cartella `agente_commenti_adk/` contiene l'agente del terzo laboratorio in un unico file, pronto per l'interfaccia di sviluppo di ADK:

```bash
git clone https://github.com/cruleon/unisal26.git
cd unisal26
pip install google-adk pandas matplotlib
# copia agente_commenti_adk/.env.example in agente_commenti_adk/.env e inserisci la tua chiave
adk web            # poi apri http://localhost:8000 e scegli "agente_commenti_adk"
```

## Contenuto

| File | Cosa contiene |
|---|---|
| `analisi_sentiment_topic_colab.ipynb` | laboratorio del 27/11: analisi di sentiment e topic |
| `valida_modello.py` | confronta le etichette delle persone con quelle del modello (accuratezza, kappa, matrice di confusione) |
| `agente_commenti_colab.ipynb` | laboratorio del 28/11: l'agente costruito a mano |
| `agente_commenti_adk_colab.ipynb` | laboratorio del 28/11: lo stesso agente con Google ADK |
| `agente_commenti_adk/` | l'agente ADK in un file `agent.py`, da avviare con `adk web` o `adk run` |
| `dati/commenti_ateneo.csv` | 120 commenti di studenti |
| `dati/commenti_analizzati.csv` | gli stessi 120 commenti già classificati (sentiment, punteggio, topic, categoria): i dati dei due laboratori sull'agente |
| `dati/da_etichettare.xlsx` | 30 commenti da etichettare a mano |
| `dati/da_etichettare_esempio_compilato.xlsx` | lo stesso file già compilato |
| `dati/progetto_*.csv` | tre dataset per il mini-progetto finale |

Tutti i commenti sono **dati di esempio scritti apposta per il corso**, non opinioni reali.
Email, telefoni e matricole che compaiono nei laboratori sull'agente sono inventati e servono solo a provare i guardrail.
