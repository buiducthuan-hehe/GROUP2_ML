from Lab4.data.scripts.data_preprocessing import prepare
from Lab4.data.scripts.eda import eda
from Lab4.scripts.training import train
from Lab4.scripts.evaluate import evaluate

def main():
    prepare()
    eda()
    train()
    evaluate()

if __name__ == '__main__':
    main()
