import numpy as np
import faiss
import requests
from sentence_transformers import SentenceTransformer
from ollama import Client


class DataAnalyzer:
    def __init__(self, data):
        self.data = data

    def count_bad_days(self):
        count = 0

        for feature in self.data['features']:
            quality = feature['properties'].get('code_qual')

            if quality in [4, 5]:  # à adapter
                count += 1

        return count

    def average_pollution(self):
        values = []
        for feature in self.data['features']:
            if feature['properties'].get('code_pm25') is not None:
                values.append(feature['properties'].get('code_pm25'))

        return sum(values) / len(values) if values else 0


class RAGPipeline:
    def __init__(self, api_url, token):
        self.api_url = api_url
        self.token = token
        # Generate embeddings with all-MiniLM-L6-v2
        self.embed_model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
        self.llm = Client(host="http://localhost:11434")
        self.documents = []
        self.index = None


    def download_data(self):
        headers = {"Authorization": f"Bearer {self.token}"}
        response = requests.get(self.api_url, headers=headers)
        #response.raise_for_status()
        return response.json()

    def build_documents(self, data):
        docs = []

        for f in data['features']:
            p = f['properties']

            text = (
                f"On {p.get('date_dif')} in {p.get('lib_zone')}, "
                f"PM2.5={p.get('code_pm25')}, PM10={p.get('code_pm10')}, "
                f"NO2={p.get('code_no2')}, O3={p.get('code_o3')}, "
                f"SO2={p.get('code_so2')}."
            )

            docs.append(text)

        self.documents = docs

    def build_index(self):
        embeddings = self.embed_model.encode(self.documents)
        embeddings = np.array(embeddings).astype("float32")

        self.index = faiss.IndexFlatL2(embeddings.shape[1])
        self.index.add(embeddings)

    def search(self, query, top_k=1):
        vec = self.embed_model.encode(query)
        vec = np.array(vec).astype("float32")

        distances, indices = self.index.search(vec.reshape(1, -1), top_k)
        return [self.documents[i] for i in indices[0]]

    def generate(self, context, query):
        prompt = f"""
        You are an AI assistant that answers questions about air quality.
        Context: {context}
        Question: {query}
        Answer:
        """

        response = self.llm.generate(
            model = "qwen3:8b",
            #model="deepseek-r1:8b",
            prompt=prompt,
            stream=False
        )
        return response["response"]

    def initialize(self):
        self.data = self.download_data()
        self.analyzer = DataAnalyzer(self.data)
        self.build_documents(self.data)
        self.build_index()

    def ask(self, question):
        context = "\n".join(self.search(question))
        return self.generate(context, question)


class Agent:
    def __init__(self, rag_pipeline):
        self.rag = rag_pipeline
        self.llm = rag_pipeline.llm

    def route_question(self, question):
        prompt = f"""
You are a router.

Decide which tool to use:
- rag
- count_bad_days
- average_pm25

ONLY return the tool name.

Question: {question}
"""

        response = self.llm.generate(
            model="qwen3:8b",
            prompt=prompt,
            stream=False
        )

        return response["response"].strip().lower()

    def run(self, question):
        analyzer = self.rag.analyzer
        tool = self.route_question(question)

        if "count_bad_days" in tool:
            result = analyzer.count_bad_days()
            return f"There were {result} days with bad air quality."

        elif "average_pm25" in tool:
            result = analyzer.average_pollution()
            return f"The average PM2.5 level was {result:.2f}."

        else:
            return self.rag.ask(question)