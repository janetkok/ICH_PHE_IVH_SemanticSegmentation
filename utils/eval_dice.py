from multiprocessing.pool import Pool

import numpy as np
from collections import OrderedDict
from batchgenerators.utilities.file_and_folder_operations import *

import scipy.stats as ss
import SimpleITK as sitk
import shutil
from medpy.metric import dc, hd95

from nnunet.postprocessing.consolidate_postprocessing import collect_cv_niftis
from typing import Tuple
import argparse

def compute_HD95(ref, pred):
    """
    ref and gt are binary integer numpy.ndarray s
    spacing is assumed to be (1, 1, 1)
    :param ref:
    :param pred:
    :return:
    """
    num_ref = np.sum(ref)
    num_pred = np.sum(pred)

    if num_ref == 0:
        if num_pred == 0:
            return 0
        else:
            return 373.12866
    elif num_pred == 0 and num_ref != 0:
        return 373.12866
    else:
        return hd95(pred, ref, (1, 1, 1))

def compute_dice(ref, pred):
    """
    ref and gt are binary integer numpy.ndarray s
    :param ref:
    :param gt:
    :return:
    """
    num_ref = np.sum(ref)
    num_pred = np.sum(pred)

    if num_ref == 0:
        if num_pred == 0:
            return np.nan
        else:
            return 0
    else:
        return dc(pred, ref)

def evaluate_case(arr: np.ndarray, arr_gt: np.ndarray):
    """
    attempting to reimplement the brats evaluation scheme
    assumes ich=1, phe=2, ivh=3
    :param arr:
    :param arr_gt:
    :return:
    """
    # ich 
    mask_gt = (arr_gt == 1).astype(int)
    mask_pred = (arr == 1).astype(int)
    dc_ich = compute_dice(mask_gt, mask_pred)
    hd95_ich = compute_HD95(mask_gt, mask_pred)
    del mask_gt, mask_pred

    # phe
    mask_gt = (arr_gt == 2).astype(int)
    mask_pred = (arr == 2).astype(int)
    dc_phe = compute_dice(mask_gt, mask_pred)
    hd95_phe = compute_HD95(mask_gt, mask_pred)
    del mask_gt, mask_pred

    # ivh
    mask_gt = (arr_gt == 3).astype(int)
    mask_pred = (arr == 3).astype(int)
    dc_ivh = compute_dice(mask_gt, mask_pred)
    hd95_ivh = compute_HD95(mask_gt, mask_pred)
    del mask_gt, mask_pred

    return dc_ich, dc_phe, dc_ivh, hd95_ich, hd95_phe, hd95_ivh


def load_evaluate(filename_gt: str, filename_pred: str):
    arr_pred = sitk.GetArrayFromImage(sitk.ReadImage(filename_pred))
    arr_gt = sitk.GetArrayFromImage(sitk.ReadImage(filename_gt))
    return evaluate_case(arr_pred, arr_gt)
    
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
    results = p.starmap(load_evaluate, zip(nii_gt_fullpath, nii_pred_fullpath))
    # now write to output file
    with open(join(folder_pred, 'results.csv'), 'w') as f:
        f.write("name,dc_ich,dc_phe,dc_ivh,hd95_ich,hd95_phe,hd95_ivh\n")
        for fname, r in zip(nii_pred, results):
            f.write(fname)
            f.write(",%0.4f,%0.4f,%0.4f,%3.3f,%3.3f,%3.3f\n" % r)

if __name__ == "__main__":
    parser = argparse.ArgumentParser("eval dice scores and hd95")
    parser.add_argument('-g', required=True, type=str, help="ground truth dir")
    parser.add_argument('-p', required=True, type=str, help="predictions dir")
    args = parser.parse_args()
    num_processes = 8

    evaluate_folder(args.p, args.g, num_processes, strict=True)
