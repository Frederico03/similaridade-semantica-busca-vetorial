import pandas as pd
import numpy as np
from chromadb import HttpClient
from huggingface_hub import InferenceClient

# =======================================
# CONFIGURAÇÕES GERAIS
# =======================================
DATASET_FILE_PATH = "dataset_jogadores.csv"
CHROMA_SERVER_URL = "http://localhost:8000"
COLLECTION_NAME = "players_semantic_search"
MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"
HF_TOKEN = ""

# Inicializa clientes
chroma_client = HttpClient(host="localhost", port=8000)
hf_client = InferenceClient(
    provider="hf-inference",
    api_key=HF_TOKEN
)

# =======================================
# FUNÇÕES AUXILIARES
# =======================================
def generate_embedding_from_text(text: str):
    """Gera um embedding vetorial semântico usando a API Hugging Face."""
    response = hf_client.feature_extraction(text, model=MODEL_ID)
    
    # Se retornar lista de listas (tokens), calcula média
    if isinstance(response[0], list):
        embedding = np.mean(response, axis=0).tolist()
    else:
        embedding = response
    return embedding

def create_text_representation(row):
    """Cria uma representação textual detalhada para cada jogador."""
    return (
        f"{row['Players']} jogou pelo {row['Teams']} na temporada {row['Seasons']}, "
        f"participando de {row['Matches']} jogos, marcando {row['Goals']} gols, "
        f"contribuindo com {row['Assists']} assistências e recebendo nota {row['Seasons Ratings']}."
    )

# =======================================
# CARREGAR OU CRIAR COLEÇÃO
# =======================================
try:
    players_collection = chroma_client.get_collection(COLLECTION_NAME)
    print(f"✅ Coleção '{COLLECTION_NAME}' conectada ao servidor Chroma.")
except Exception:
    print(f"⚙️ Criando coleção '{COLLECTION_NAME}' no servidor Chroma...")

    # Carregar dataset
    player_dataset = pd.read_csv(DATASET_FILE_PATH)

    # Criar colunas textuais e embeddings
    player_dataset["text_representation"] = player_dataset.apply(create_text_representation, axis=1)
    player_dataset["embedding_vector"] = player_dataset["text_representation"].apply(generate_embedding_from_text)

    # Criar coleção no servidor
    players_collection = chroma_client.create_collection(COLLECTION_NAME)

    # Enviar dados para o Chroma
    print("💾 Enviando embeddings ao servidor Chroma...")
    for _, player in player_dataset.iterrows():
        players_collection.add(
            ids=[f"{player['Players']}_{player['Seasons']}"],
            documents=[player["text_representation"]],
            metadatas={
                "nome": player["Players"],
                "time": player["Teams"],
                "season": player["Seasons"],
                "jogos": player["Matches"],
                "gols": player["Goals"],
                "assistencias": player["Assists"],
                "nota": player["Seasons Ratings"]
            },
            embeddings=[player["embedding_vector"]]
        )
    print("✅ Dados enviados ao servidor Chroma com sucesso!")

# =======================================
# LOOP DE CONSULTAS INTERATIVO
# =======================================
print("\n🧠 Busca Semântica de Jogadores conectada ao Chroma (Docker).")
print("Digite sua pergunta (ou 'sair' para encerrar)\n")

while True:
    user_query = input("🔎 Query: ").strip()
    if user_query.lower() in ["sair", "exit", "quit"]:
        print("👋 Encerrando aplicação...")
        break

    query_embedding = generate_embedding_from_text(user_query)

    search_results = players_collection.query(
        query_embeddings=[query_embedding],
        n_results=5
    )
    print(f"{search_results}\n")
    print("\n🎯 Resultados Encontrados:")
    for document, metadata in zip(search_results["documents"][0], search_results["metadatas"][0]):
        print(
            f"➡️ {metadata['nome']} ({metadata['time']} - {metadata['season']}) | "
            f"Jogos: {metadata['jogos']} | Gols: {metadata['gols']} | "
            f"Assistências: {metadata['assistencias']} | Nota: {metadata['nota']}"
        )
        print(f"   {document}\n")

    print("-" * 70)
