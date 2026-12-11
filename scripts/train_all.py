from rainflood.config import load_config
from rainflood.training import train_inundation, train_rainfall

if __name__ == "__main__":
    cfg = load_config()
    print(train_rainfall.train(cfg))
    print(train_inundation.train(cfg))
