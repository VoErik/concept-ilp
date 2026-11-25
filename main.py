from utils import build_parser

def train():
    ...

def evaluate():
    ...

def inference():
    ...


def run(args):
    # if args.train:
    # train model on CUB 
    # evaluate model on CUB

    # if args.eval:
    # evaluate model on CUB

    # if args.inference:
    # start inference UI

    ...


if __name__ == "__main__":
    p = build_parser()
    args = p.parse_args()

    run(args)
