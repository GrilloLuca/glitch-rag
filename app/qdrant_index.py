import re

# Qdrant accetta come id solo interi senza segno o UUID. I nostri id sono 12 cifre
# esadecimali (48 bit): come intero entrano in 64 bit e si possono riconvertire.


def point_id(record_id: str) -> int:
    return int(record_id, 16)


def collection_name(kind: str, embedding_model: str) -> str:
    """Il modello di embedding fa parte del nome: con un altro modello la collezione
    non esiste, e l'errore arriva subito invece di risultati sbagliati."""
    return f"{kind}-{re.sub(r'[^A-Za-z0-9_-]', '-', embedding_model)}"
