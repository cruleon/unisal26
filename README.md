# Analisi di sentiment e topic con l'AI generativa · laboratorio

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/cruleon/unisal26/blob/main/analisi_sentiment_topic_colab.ipynb)

Laboratorio pratico: con **Gemini** analizziamo i commenti degli studenti di un ateneo (sentiment, topic, parole chiave),
confrontiamo prompt diversi, validiamo il modello con etichette umane, usiamo gli embedding e chiudiamo con un mini-progetto.

## Come si usa

1. Clicca il pulsante **Open in Colab** qui sopra.
2. Esegui le celle dall'alto verso il basso. Il **Passo 1b** scarica da solo i file di questo repository.
3. Serve una chiave API personale di Google, da creare su [Google AI Studio](https://aistudio.google.com/apikey).
   Puoi salvarla nei *Secrets* di Colab (icona 🔑) con il nome `GEMINI_API_KEY`. **Non scriverla mai nel codice.**

## Contenuto

| File | Cosa contiene |
|---|---|
| `analisi_sentiment_topic_colab.ipynb` | il notebook del laboratorio |
| `valida_modello.py` | confronta le etichette delle persone con quelle del modello (accuratezza, kappa, matrice di confusione) |
| `dati/commenti_ateneo.csv` | 120 commenti di studenti |
| `dati/da_etichettare.xlsx` | 30 commenti da etichettare a mano (Blocco C) |
| `dati/da_etichettare_esempio_compilato.xlsx` | lo stesso file già compilato |
| `dati/progetto_*.csv` | tre dataset per il mini-progetto finale |

Tutti i commenti sono **dati di esempio scritti apposta per il corso**, non opinioni reali.
