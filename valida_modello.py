# -*- coding: utf-8 -*-
"""
Validazione del modello: confronta il sentiment scelto dalle persone con quello del modello.

Uso dal terminale:
    python valida_modello.py dati/da_etichettare.xlsx
    python valida_modello.py dati/da_etichettare.xlsx --output report_validazione.xlsx
    python valida_modello.py dati/da_etichettare.xlsx --predizioni predizioni_modello.csv

Senza --predizioni lo script chiede a Gemini di classificare i commenti (serve la chiave API,
letta dalla variabile d'ambiente GEMINI_API_KEY oppure richiesta a schermo).
Con --predizioni usa un file già pronto con le colonne: id, sentiment_modello.

Uso dal notebook:
    import valida_modello as vm
    umano = vm.carica_etichette("dati/da_etichettare.xlsx")
    risultato = vm.confronta(umano["sentiment_umano"], predizioni_del_modello)
    vm.stampa_report(risultato)
"""
import argparse
import os
import sys
from getpass import getpass
from pathlib import Path

import pandas as pd

ETICHETTE = ["positivo", "neutro", "negativo"]


# ---------------------------------------------------------------------------
# 1. Lettura del file compilato dalle persone
# ---------------------------------------------------------------------------
def normalizza(valore):
    """Riporta un'etichetta scritta a mano ('Positivo ', 'NEG', '+') a positivo/neutro/negativo."""
    if valore is None or (isinstance(valore, float) and pd.isna(valore)):
        return None
    v = str(valore).strip().lower()
    if v in ("+", "pos") or v.startswith("posit"):
        return "positivo"
    if v in ("-", "neg") or v.startswith("negat"):
        return "negativo"
    if v in ("0", "=", "neu") or v.startswith("neutr"):
        return "neutro"
    return None


def carica_etichette(percorso, colonna="sentiment"):
    """Legge il file compilato (xlsx o csv) e restituisce id, commento, sentiment_umano."""
    percorso = Path(percorso)
    if percorso.suffix.lower() in (".xlsx", ".xls"):
        df = pd.read_excel(percorso, sheet_name="Etichette")
    else:
        df = pd.read_csv(percorso, sep=None, engine="python", encoding="utf-8-sig")

    if colonna not in df.columns:
        raise ValueError(f"Nel file manca la colonna '{colonna}'. Colonne trovate: {list(df.columns)}")

    df["sentiment_umano"] = df[colonna].map(normalizza)
    non_validi = df[df[colonna].notna() & df["sentiment_umano"].isna()]
    if len(non_validi):
        print(f"⚠ {len(non_validi)} valori non riconosciuti (ignorati): {non_validi[colonna].unique().tolist()}")

    vuoti = df["sentiment_umano"].isna().sum()
    if vuoti:
        print(f"⚠ {vuoti} commenti senza etichetta: non verranno considerati.")
    df = df.dropna(subset=["sentiment_umano"]).reset_index(drop=True)
    if df.empty:
        raise ValueError("Nessun commento etichettato: compila la colonna 'sentiment' prima di validare.")
    return df[["id", "commento", "sentiment_umano"]]


# ---------------------------------------------------------------------------
# 2. Le metriche
# ---------------------------------------------------------------------------
def matrice_confusione(umano, modello):
    """Righe = etichetta della persona, colonne = etichetta del modello."""
    m = pd.crosstab(pd.Categorical(umano, ETICHETTE), pd.Categorical(modello, ETICHETTE),
                    rownames=["persona"], colnames=["modello"], dropna=False)
    return m.reindex(index=ETICHETTE, columns=ETICHETTE, fill_value=0)


def kappa_di_cohen(matrice):
    """Accordo 'al netto del caso': 1 = accordo perfetto, 0 = come tirare a indovinare."""
    n = matrice.values.sum()
    osservato = matrice.values.trace() / n
    atteso = (matrice.sum(axis=1).values * matrice.sum(axis=0).values).sum() / n ** 2
    return (osservato - atteso) / (1 - atteso) if atteso < 1 else 1.0


def confronta(umano, modello, testi=None, ids=None):
    """Confronta due liste di etichette e restituisce un dizionario con tutte le metriche."""
    umano = pd.Series(list(umano), dtype="object").map(normalizza)
    modello = pd.Series(list(modello), dtype="object").map(normalizza)
    validi = umano.notna() & modello.notna()
    if (~validi).any():
        print(f"⚠ {(~validi).sum()} righe senza risposta valida del modello: escluse dal calcolo.")

    u, m = umano[validi], modello[validi]
    matrice = matrice_confusione(u, m)

    per_classe = []
    for e in ETICHETTE:
        vero_pos = matrice.loc[e, e]
        precisione = vero_pos / matrice[e].sum() if matrice[e].sum() else float("nan")
        richiamo = vero_pos / matrice.loc[e].sum() if matrice.loc[e].sum() else float("nan")
        f1 = (2 * precisione * richiamo / (precisione + richiamo)
              if precisione + richiamo and not pd.isna(precisione + richiamo) else float("nan"))
        per_classe.append({"etichetta": e, "commenti (persona)": int(matrice.loc[e].sum()),
                           "precisione": precisione, "richiamo": richiamo, "F1": f1})

    disaccordi = pd.DataFrame({
        "id": list(ids) if ids is not None else range(1, len(umano) + 1),
        "commento": list(testi) if testi is not None else [""] * len(umano),
        "persona": umano, "modello": modello,
    })
    disaccordi = disaccordi[validi & (umano != modello)].reset_index(drop=True)

    return {
        "n": int(validi.sum()),
        "accuratezza": float((u == m).mean()),
        "kappa": float(kappa_di_cohen(matrice)),
        "matrice": matrice,
        "per_classe": pd.DataFrame(per_classe).set_index("etichetta"),
        "disaccordi": disaccordi,
    }


def giudizio_kappa(k):
    if k >= 0.8:
        return "accordo quasi perfetto"
    if k >= 0.6:
        return "accordo buono"
    if k >= 0.4:
        return "accordo moderato"
    if k >= 0.2:
        return "accordo scarso"
    return "accordo molto scarso"


def stampa_report(r):
    print(f"Commenti confrontati: {r['n']}")
    print(f"Accuratezza:          {r['accuratezza']:.0%}  (quante volte persona e modello scelgono la stessa etichetta)")
    print(f"Kappa di Cohen:       {r['kappa']:.2f}  → {giudizio_kappa(r['kappa'])}")
    print("\nMatrice di confusione (righe = persona, colonne = modello):")
    print(r["matrice"].to_string())
    print("\nPer etichetta:")
    print(r["per_classe"].round(2).to_string())
    print(f"\nDisaccordi: {len(r['disaccordi'])}")
    for _, d in r["disaccordi"].iterrows():
        print(f"  [{d['id']}] persona={d['persona']:<8} modello={d['modello']:<8} | {d['commento']}")


def salva_report(r, percorso):
    sintesi = pd.DataFrame({
        "metrica": ["commenti confrontati", "accuratezza", "kappa di Cohen", "giudizio"],
        "valore": [r["n"], round(r["accuratezza"], 3), round(r["kappa"], 3), giudizio_kappa(r["kappa"])],
    })
    with pd.ExcelWriter(percorso) as w:
        sintesi.to_excel(w, sheet_name="Sintesi", index=False)
        r["matrice"].to_excel(w, sheet_name="Matrice di confusione")
        r["per_classe"].round(3).to_excel(w, sheet_name="Per etichetta")
        r["disaccordi"].to_excel(w, sheet_name="Disaccordi", index=False)
    print(f"\nReport salvato in: {percorso}")


# ---------------------------------------------------------------------------
# 3. Classificazione con Gemini (usata solo se non si passa --predizioni)
# ---------------------------------------------------------------------------
PROMPT_BASE = """Sei un analista che legge i commenti lasciati dagli studenti.
Per ogni commento indica il sentiment complessivo: positivo, neutro o negativo.
Regole:
- Se il commento contiene sia aspetti positivi che negativi, scegli il sentiment che prevale.
- Considera l'ironia e il sarcasmo: "bellissimo, un'altra ora di coda" è negativo.
- Domande, annunci e informazioni senza giudizio sono neutri."""


def classifica_con_gemini(testi, modello="gemini-3.8-flash", prompt=PROMPT_BASE, api_key=None):
    from typing import Literal

    from google import genai
    from google.genai import types
    from pydantic import BaseModel

    class Sentiment(BaseModel):
        sentiment: Literal["positivo", "neutro", "negativo"]

    api_key = api_key or os.environ.get("GEMINI_API_KEY") or getpass("Incolla la tua API key e premi Invio: ")
    client = genai.Client(api_key=api_key,
                          http_options=types.HttpOptions(retry_options=types.HttpRetryOptions(attempts=5)))
    risultati = []
    for i, t in enumerate(testi, 1):
        try:
            r = client.models.generate_content(
                model=modello,
                contents=f"Commento da analizzare:\n<commento>\n{t}\n</commento>",
                config=types.GenerateContentConfig(
                    system_instruction=prompt,
                    response_mime_type="application/json",
                    response_schema=Sentiment,
                    thinking_config=types.ThinkingConfig(thinking_level="low"),
                ),
            )
            risultati.append(r.parsed.sentiment if r.parsed else None)
        except Exception as e:  # noqa: BLE001 - vogliamo proseguire anche se un commento fallisce
            print(f"  ⚠ errore sul commento {i}: {e}")
            risultati.append(None)
        print(f"  [{i}/{len(testi)}] {risultati[-1]}")
    return risultati


# ---------------------------------------------------------------------------
# 4. Uso da terminale
# ---------------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser(description="Confronta il sentiment delle persone con quello del modello.")
    p.add_argument("file_etichettato", help="file .xlsx o .csv compilato (colonne id, commento, sentiment)")
    p.add_argument("--predizioni", help="file csv/xlsx con colonne id, sentiment_modello (salta la chiamata a Gemini)")
    p.add_argument("--modello", default="gemini-3.8-flash", help="nome del modello Gemini")
    p.add_argument("--colonna", default="sentiment", help="nome della colonna compilata dalle persone")
    p.add_argument("--output", default="report_validazione.xlsx", help="file Excel del report")
    a = p.parse_args()

    umano = carica_etichette(a.file_etichettato, a.colonna)
    print(f"Etichette caricate: {len(umano)}\n")

    if a.predizioni:
        pr = Path(a.predizioni)
        pred = pd.read_excel(pr) if pr.suffix.lower() in (".xlsx", ".xls") else \
            pd.read_csv(pr, sep=None, engine="python", encoding="utf-8-sig")
        umano = umano.merge(pred[["id", "sentiment_modello"]], on="id", how="left")
    else:
        print("Chiedo al modello di classificare i commenti...")
        umano["sentiment_modello"] = classifica_con_gemini(umano["commento"].tolist(), a.modello)
        umano[["id", "commento", "sentiment_modello"]].to_csv("predizioni_modello.csv", index=False, sep=";",
                                                            encoding="utf-8-sig")
        print("Predizioni salvate in: predizioni_modello.csv\n")

    r = confronta(umano["sentiment_umano"], umano["sentiment_modello"], umano["commento"], umano["id"])
    stampa_report(r)
    salva_report(r, a.output)


if __name__ == "__main__":
    sys.exit(main())
