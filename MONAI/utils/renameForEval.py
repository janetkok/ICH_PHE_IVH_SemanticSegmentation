import os
import argparse


def rename(ground_dir,pred_dir):
    """rename nifti filenames"""
	os.chdir(ground_dir)
	for filename in os.listdir(os.getcwd()):
    		new = filename.split('_')[0]+'.nii.gz'
   		 os.rename(filename,new)

	os.chdir(pred_dir)
	for filename in os.listdir(os.getcwd()):
   		new = filename.split('_')[0]+'.nii.gz'
    		os.rename(filename,new)



    
if __name__ == "__main__":
    parser = argparse.ArgumentParser("rename nifti filenames for evaluation purposes")
    parser.add_argument('-g', required=True, type=str, help="ground truth dir")
    parser.add_argument('-p', required=True, type=str, help="predictions dir")
    args = parser.parse_args()
    
    rename(args.g,args.p)