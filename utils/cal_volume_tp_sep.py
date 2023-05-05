

from batchgenerators.utilities.file_and_folder_operations import *
import os
import re
from sklearn.model_selection import KFold
from collections import OrderedDict
import numpy as np
import SimpleITK as sitk
from multiprocessing.pool import Pool

import numpy as np
from collections import OrderedDict

import scipy.stats as ss
import SimpleITK as sitk
import shutil
from medpy.metric import dc, hd95

from nnunet.postprocessing.consolidate_postprocessing import collect_cv_niftis
from typing import Tuple
import argparse



def evaluate_case(filename_gt: str, filename_pred: str):
    """
    attempting to reimplement the brats evaluation scheme
    assumes ich=1, phe=2, ivh=3
    :param arr:
    :param arr_gt:
    :return:
    """
    gseg = sitk.ReadImage(filename_gt)
    pseg = sitk.ReadImage(filename_pred)

    gresolution = gseg.GetSpacing()
    gvoxel_volume_ml = np.prod(gresolution)
    presolution = pseg.GetSpacing()
    pvoxel_volume_ml = np.prod(presolution)

    arr_gt = sitk.GetArrayFromImage(gseg)
    arr_pred = sitk.GetArrayFromImage(pseg)

    #ich
    mask_gt = np.sum((arr_gt == 1).astype(int))
    mask_pred = np.sum((arr_pred == 1).astype(int))
    tvol_ich = mask_gt*gvoxel_volume_ml/1000
    pvol_ich = mask_pred*pvoxel_volume_ml/1000
    del mask_gt,mask_pred

    #phe
    mask_gt = np.sum((arr_gt == 2).astype(int))
    mask_pred = np.sum((arr_pred == 2).astype(int))
    tvol_phe = mask_gt*gvoxel_volume_ml/1000
    pvol_phe = mask_pred*pvoxel_volume_ml/1000
    del mask_gt,mask_pred

    #phe
    mask_gt = np.sum((arr_gt == 3).astype(int))
    mask_pred = np.sum((arr_pred == 3).astype(int))
    tvol_ivh = mask_gt*gvoxel_volume_ml/1000
    pvol_ivh = mask_pred*pvoxel_volume_ml/1000
    del mask_gt,mask_pred
    
    
    return tvol_ich,tvol_phe,tvol_ivh,pvol_ich,pvol_phe,pvol_ivh


def evaluate_folder(folder_pred, folder_gt, num_processes: int = 24, strict=False):

    nii_pred = subfiles(folder_pred, suffix='.nii.gz', join=False)
    if len(nii_pred) == 0:
        return
    nii_gt = subfiles(folder_gt, suffix='.nii.gz', join=False)
    assert all([i in nii_gt for i in nii_pred]), 'not all predicted niftis have a reference file!'
    if strict:
        assert all([i in nii_pred for i in nii_gt]), 'not all gt niftis have a predicted file!'
    p = Pool(num_processes)

    nii_pred_fullpath = [join(folder_pred, i) for i in nii_pred]
    nii_gt_fullpath = [join(folder_gt, i) for i in nii_pred]
    results = p.starmap(evaluate_case, zip(nii_gt_fullpath, nii_pred_fullpath))
    # now write to output file
    with open(join(folder_pred, 'volume_ich.csv'), 'w') as ich,open(join(folder_pred, 'volume_phe.csv'), 'w') as phe,open(join(folder_pred, 'volume_ivh.csv'), 'w') as ivh:
        for tvol_ich,tvol_phe,tvol_ivh,pvol_ich,pvol_phe,pvol_ivh in results:
            ich.write("%.4f,%.4f\n" % (tvol_ich,pvol_ich))
            phe.write("%.4f,%.4f\n" % (tvol_phe,pvol_phe))
            ivh.write("%.4f,%.4f\n" % (tvol_ivh,pvol_ivh))

if __name__ == "__main__":
    parser = argparse.ArgumentParser("cal volume true vs predicted")
    parser.add_argument('-g', required=True, type=str, help="ground truth dir")
    parser.add_argument('-p', required=True, type=str, help="predictions dir")
    args = parser.parse_args()
    num_processes = 8


    evaluate_folder(args.p, args.g, num_processes, strict=True)