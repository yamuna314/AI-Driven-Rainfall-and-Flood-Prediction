from rainflood.config import load_config
from rainflood.data.scenes import save_scenes

if __name__ == "__main__":
    print("saved", save_scenes(load_config()))
