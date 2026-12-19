# Frequency Feature-Enhanced Transformer for Image Super-Resolution

## Dependencies
- Python 3.9
- PyTorch 2.1.0+cu118

```
pip install -r requirements.txt
pip install -e . --no-build-isolation
```

## Datasets

|  Training Set   | Testing Set   |
|  ----  | ----  |
|  DIV2K | Set5 + Set14 + BSD100 + Urban100 + Manga109  |

The structure of the training set is as follows:
```
|-- datasets
    |-- SISR
        |-- train
            |-- DIV2K_train_HR
            |-- DIV2K_train_LR_bicubic
                |-- X2
                |-- X3
                |-- X4
```
The structure of the testing sets is as follows:
```
|-- datasets
    |-- SISR
        |-- test
            |-- Set5
                |-- HR
                |-- LR_bicubic
                    |-- X2
                    |-- X3
                    |-- X4
            |-- Set14
                |-- HR
                |-- LR_bicubic
                    |-- X2
                    |-- X3
                    |-- X4
            |-- B100
                |-- HR
                |-- LR_bicubic
                    |-- X2
                    |-- X3
                    |-- X4
            |-- Urban100
                |-- HR
                |-- LR_bicubic
                    |-- X2
                    |-- X3
                    |-- X4
            |-- Manga109
                |-- HR
                |-- LR_bicubic
                    |-- X2
                    |-- X3
                    |-- X4
```

Note: the datasets are not included in this repository due to their size.

## Implementation of FFET
### Train (single GPU)

```shell
#scale factor 2
python -m basicsr.train -opt options/train/FFET/FFET_x2.yml --launcher none
#scale factor 3
python -m basicsr.train -opt options/train/FFET/FFET_x3.yml --launcher none
#scale factor 4
python -m basicsr.train -opt options/train/FFET/FFET_x4.yml --launcher none
```

### Test
```shell
#scale factor 2
python -m scripts.test_SISR --scale 2 --model_path './experiments/pretrained_models/FFET_x2.pth'
#scale factor 3
python -m scripts.test_SISR --scale 3 --model_path './experiments/pretrained_models/FFET_x3.pth'
#scale factor 4
python -m scripts.test_SISR --scale 4 --model_path './experiments/pretrained_models/FFET_x4.pth'
```
