import nipype.interfaces.fsl as fsl
from batchgenerators.utilities.file_and_folder_operations import *
import re
import numpy as np

base_im = "/db/proj-tich2/preprocessing/nnUNet_raw_data_base/nnUNet_raw_data/Task100_TICH2/imagesTr"
base_lb = "/db/proj-tich2/preprocessing/nnUNet_raw_data_base/nnUNet_raw_data/Task100_TICH2/labelsTr"

mask_dir = "/db/proj-tich2/preprocessing/nnUNet_raw_data_base/nnUNet_raw_data/Task100_TICH2/masksTr"
maybe_mkdir_p(mask_dir)

mybet = fsl.BET()

for p in os.listdir(base_lb):
    case_id = re.findall("(\d+)", p)[0]
    input_file = join(base_im, case_id +"_0000.nii.gz")
    output_file = join(mask_dir,p)
    result = mybet.run(in_file=input_file, out_file=output_file, frac=0.05,mask=True,no_output =True)

print('done')