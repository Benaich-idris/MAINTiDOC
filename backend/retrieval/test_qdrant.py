
from qdrant_client import QdrantClient


def main():
    client = QdrantClient(
        url="http://localhost:6333",
        timeout=10
    )

    print("Connecting to Qdrant...")

    try:
        collections = client.get_collections()

        print("Connection successful!")
        print("Available collections:")

        if not collections.collections:
            print("No collections yet.")

        for collection in collections.collections:
            print(f"- {collection.name}")

    except Exception as error:
        print(f"Connection failed: {error}")


if __name__ == "__main__":
    main()
