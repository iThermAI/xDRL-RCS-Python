from traceback import format_exc
from main_src.main_utils import run


if __name__ == "__main__":
    try:
        run()
    except:
        print(f"Error in DRL service run:\n\n{format_exc()}")
