# DSIGAN

Official implementation of the paper: "DSIGAN: A Dual Branch Style Injection Generative Adversarial Network for Pan-sharpening" published in IEEE JSTARS.

### Requirements
- Linux or Windows (Linux recommended)
- Python 3.8+
- GDAL (Mandatory for .tif handling)
- Install dependencies:
  pip install -r requirements.txt

    pip install -r requirements.txt

### Quick Start
To verify the environment and model logic without external data, run the automated workflow:

    python run.py

What this script does:
- Generates synthetic .tif remote sensing images in the ./data directory.
- Executes a 2-epoch training loop to verify backpropagation and checkpoint saving.
- Automatically performs a test inference to ensure the pipeline is deployment-ready.

### Usage Example
You can train or test the model using the following command-line interface:

    # Training example
    python main.py --dataset_name ZY-3 --batch_size 8 --epochs 500 --lr 0.0001 --cuda --outpath ./results

    # Testing example
    python main.py --dataset_name ZY-3 --cuda --checkpoint ./results/dsigan_epoch_500.pth --test_only

### Training with Your Own Data

To use your own dataset for formal research:
1. Naming Convention: Ensure your image files follow the convention in dataset.py 
   (e.g., [ID]_pan.tif, [ID]_lr.tif, [ID]_lr_u.tif).
2. Path Configuration: Use the --outpath and --dataset_name arguments in main.py 
   to point to your local directories. Avoid hardcoding absolute paths.


### Citation
If you find our work useful, please consider citing our paper.

    @ARTICLE{Feng_2026_JSTARS,
      journal={IEEE Journal of Selected Topics in Applied Earth Observations and Remote Sensing}, 
      title={DSIGAN: A Dual Branch Style Injection Generative Adversarial Network for Pan-sharpening}, 
      author={Feng, Yajie and Wang, Yongzhi and Cheng, Yigao and Zeng, Zhijie and Ji, Zheng},
      year={2026},
      volume={},
      number={},
      pages={1-21},
      doi={10.1109/JSTARS.2026.3689424}
    }
