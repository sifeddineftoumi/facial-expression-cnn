"""Package `fer` : reconnaissance d'expressions faciales (FER-2013) avec un CNN.

Ce fichier est volontairement léger : il n'importe AUCUN sous-module afin que
`import fer` (et donc `check_dataset.py`) reste instantané et ne charge pas
TensorFlow. Chaque module s'importe explicitement :

    from fer import config
    from fer.dataset import create_train_val_datasets
    from fer.model import build_cnn
"""

__version__ = "0.1.0"
