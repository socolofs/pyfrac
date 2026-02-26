# This part of the meson.build cycle installs all the required package
# files and extension modules

# List all Python source files to include
python_sources = [
  '__init__.py',
  'eos_tools.py',
  'fate_model.py',
  'fate_tools.py',
  'lfm.py',
  'meson.build',
  'model_coupling.py',
  'siahaan_model.py',
  'siahaan_tools.py',
  'ssf.py',
  'ut_model.py',
  'ut_tools.py',
  'utf.py'
]

test_sources = [
  'test/test_eos_tools.py',
  'test/test_fate_model.py',
  'test/test_model_coupling.py',
  'test/test_objects.py',
  'test/test_siahaan_tools.py',
  'test/test_siahaan_model.py',
  'test/test_ut_model.py',
  'test/test_ut_tools.py'
  ]

data_sources = [
  'data/chemical_properties.xlsx',
  'data/GroupsData.csv',
  'data/p_salinity.txt',
  'data/rock_const_data.csv',
  'data/rock_profile_data.csv',
  'data/siahaan_from_file.dat',
  'data/siahaan_from_constants.dat',
  'data/solubilities.xlsx',
  'data/UserData.csv'
]

# Install the Python source files
py3.install_sources(
  python_sources,
  subdir: 'pyfrac'
)

# Install the package test files
py3.install_sources(
  test_sources,
  subdir: 'pyfrac/test',
  install_tag: 'tests'
) 

# Install the package data files
py3.install_sources(
  data_sources,
  subdir: 'pyfrac/data',
  install_tag: 'data'
) 



