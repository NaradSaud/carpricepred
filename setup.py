from setuptools import find_packages, setup
from typing import List

HYPEN_E_DOT = '-e .'
def get_requirements(file_path:str)-> List[str]:
    # function to return list of requirements

    requirements = []
    with open(file_path) as file_obj:
        requirements = file_obj.readlines()
        requirements = [req.strip() for req in requirements]
        if HYPEN_E_DOT in requirements:
            requirements.remove(HYPEN_E_DOT)
    return requirements
setup(
    name = 'carpred',
    version = '0.0.0',
    author = 'narad',
    author_email = 'naradsaud29@gmail.com',
    packages = find_packages(),
    install_requires= get_requirements('requirements.txt'),



)
