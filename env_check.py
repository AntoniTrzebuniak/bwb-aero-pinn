
import torch; 
import modulus; 
import modulus.sym;
import pyvista; 
import h5py; 
print('---'); 
print('SUKCES: Wszystko zainstalowane!');
print('GPU:', torch.cuda.get_device_name(0));
print('NumPy:', modulus.sym.__file__)
