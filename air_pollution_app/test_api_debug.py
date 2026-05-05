import logging
import sys
from utils.data_source import fetch_from_api

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s", stream=sys.stdout)

if __name__ == "__main__":
    print("Testing fetch_from_api...")
    result = fetch_from_api()
    print("\nResult:", result)
