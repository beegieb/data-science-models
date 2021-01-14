from distutils.core import setup

version = '1.0.1'

setup(
    name='data_science_models',
    packages=['data_science_models', 'data_science_models.models'],
    version=version,
    description='Python package for ML Models',
    url='https://github.com/beegieb/data-science-models',
    keywords=['python', 'machine', 'learning', 'engagement', 'ltv', 'lifetime', 'value'],
    classifiers=[
        'Programming Language :: Python',
        'Intended Audience :: Developers',
        'Programming Language :: Python :: 3.7',
        'Topic :: Scientific/Engineering :: Mathematics',
        'Topic :: Scientific/Engineering :: Visualization',
    ],
    install_requires=[
        'numpy',
        'scipy',
        'pandas'
    ],
)
