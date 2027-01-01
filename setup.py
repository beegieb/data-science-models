try:
    from setuptools import setup
except ImportError:
    from distutils.core import setup

version = '1.0.4'

setup(
    name='data_science_models',
    packages=['data_science_models', 'data_science_models.models'],
    version=version,
    description='Python package for product forecasting, customer engagement, and diffusion models',
    author='Miroslaw Horbal',
    url='https://github.com/beegieb/data-science-models',
    license='MIT',
    keywords=['python', 'machine', 'learning', 'engagement', 'ltv', 'lifetime', 'value', 'bass', 'diffusion'],
    classifiers=[
        'License :: OSI Approved :: MIT License',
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
