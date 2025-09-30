from config import cfg
from data.splits import make_and_save_splits

if __name__ == "__main__":
    make_and_save_splits(cfg)
