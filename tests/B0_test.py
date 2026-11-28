import SimpleITK as sitk

img = sitk.ReadImage("path/to/B0/image.nii.gz")

print("Size XYZ:", img.GetSize())
print("Spacing XYZ:", img.GetSpacing())