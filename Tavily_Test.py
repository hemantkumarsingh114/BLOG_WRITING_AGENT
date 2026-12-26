from dotenv import load_dotenv
from langchain_tavily import TavilySearch

load_dotenv()

# Searching-->
tool = TavilySearch(max_results=2)
results = tool.invoke({"query": "ChatGPT version releases and updates from 2022 to 2026"})
for item in results["results"]:
     print("\nTitle:", item["title"])
     print("URL:", item["url"])
     print("Content:", item["content"])