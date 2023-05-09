# Semantic segmentation of ICH, PHE, IVH in CT scan of patients with spontaneous ICH (TICH-2 dataset)

This is a simple guide on how to setup, train and evaluate the segmentation models used in the paper of "Semantic segmentation and quantification of spontaneous intracerebral haemorrhage on CT images using deep learning". The segmentation pipelines used include [MONAI](https://github.com/Project-MONAI/MONAI), [BLAST-CT](https://github.com/biomedia-mira/blast-ct), and [nnU-Net](https://github.com/MIC-DKFZ/nnUNet/tree/nnunetv1). 

Note that the trained models are available upon request. 

The paper is available on : https://pubs.rsna.org/doi/10.1148/ryai.220096

## Data
[TICH-2 dataset](https://pubmed.ncbi.nlm.nih.gov/29778325/)

# Table of contents
1. [MONAI](#MONAI)
2. [BLAST-CT](#BLAST-CT)
3. [nnU-Net](#nnU-Net)
4. [Additional utilities](#Additional-utilities)

# MONAI 
Basic UNET and DeepLabv3+ model
### Prerequeisite 
* MONAI: 0.4.0+9.g36b8302
* Numpy: 1.19.5
* Pytorch: 1.7.1

* Optional dependencies
    * Pytorch Ignite: 0.4.2
    * Nibabel: 3.2.1
    * scikit-image: 0.17.2
    * Pillow: 8.1.0
    * Tensorboard: 2.4.1
    * gdown: 3.12.2
    * TorchVision: 0.8.2
    * ITK: 5.1.2
    * tqdm: 4.54.1

Please install [MONAI](https://github.com/Project-MONAI/MONAI) editable installation and place the deeplab.py file in the monai/networks/nets folder.

### Model training
```
python unet.py train --data_folder RAW_DATA_FOLDERNAME --model_folder MODEL_OUTPUT_FOLDER
```
The same goes to deeplabv3+ model, just replace `unet.py` with `deeplab.py`.

### Training visualisation
```
%tensorboard --logdir MODEL_OUTPUT_FOLDER
```
### Run inference
```
python unet.py infer --data_folder RAW_DATA_FOLDERNAME --model_folder MODEL_OUTPUT_FOLDER --prediction_folder PREDICTION_OUTPUT_FOLDER
```
The same goes to deeplabv3+ model, just replace `unet.py` with `deeplab.py`.

### Rename files for later model evaluation
In utils folder of MONAI:
```
python renameForEval.py -g GROUNDTRUTH_FOLDER -p PREDICTION_FOLDER
```

# BLAST-CT
Please follow the instructions in [BLAST-CT](https://github.com/biomedia-mira/blast-ct) to setup, perform training and inference.

### Config file and raw data files
The training config of this paper is in the raw_data folder. To continue to use the current split of 90:10 in this paper, I have supplied the `train.csv` and `val.csv` files. You can placed the nifti files in the specified location as written in those files

### Mask sampling
The blast-ct pipeline require mask sampling of tumour. I recommend the use of [FSL](https://fsl.fmrib.ox.ac.uk/fsl/fslwiki/FslInstallation) to generate the sampling mask. Sample code is in the utils/blast_gen_mask.py


# nnU-Net
Please install [nnU-Netv1](https://github.com/MIC-DKFZ/nnUNet/tree/nnunetv1) editable installation and place the `nnUNet/nnunet/training/loss_function` and `nnUNet/nnunet/training/network_training` files in the respective exisiting folders.

Please follow the instructions in the [nnU-Net github page](https://github.com/MIC-DKFZ/nnUNet/tree/nnunetv1) for setup, training and inference. 

In this paper, I split the data into 90:10 and the necessary `dataset.json` and `splits_final.pkl` files are placed in `nnUNet\nnUNet_raw_data\TASK100_TICH2` for your usage if you wanted to use this split.


# Additional utilities
Prerequisite
* nnU-Net
* Pytorch: 1.7.1

### Data exploration
```
python utils/data_explore.py
```

### Performance evaluation
```
python eval_dice.py -g GROUNDTRUTH_FOLDER -p PREDICTION_FOLDER
```
### Lesion volume estimation
```
python cal_volume_tp_sp.py -g GROUNDTRUTH_FOLDER -p PREDICTION_FOLDER
```
