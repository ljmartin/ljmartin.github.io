---
title: Fast Jaccard Similarities with SimSIMD
date: 2026-07-08
---
# Fast Jaccard Similarities with SimSIMD

There are algorithmic tricks to get the nearest neighbour of a query compound, from within a large database, according to Jaccard (a.k.a. Tanimoto) similarity. Sometimes, though, you just want _all_ similarities. Naturally, you would want them as fast as possible. Hopefully you think of [NextMove's Arthor](https://www.nextmovesoftware.com/arthor.html), or [Andrew Dalke's chemfp](https://chemfp.com/index.html) for this task. These packages can use those algorithmic tricks (like the [BitBound algorithm](https://pmc.ncbi.nlm.nih.gov/articles/PMC2527184/)) to speed up searches but, as far as I can tell, their main feature is very fast brute force calculation using hardware acceleration. The details go beyond me, but the gist is that modern processors can work on multiple binary chunks in parallel 'lanes'. 

Since last I checked, there's now an open-source library, SimSIMD, that offers a `jaccard` function for hardware accelerated, brute force, Jaccard similarity calculation. Using this function requires formatting the fingerprint matrix in a slightly different way: as bytes, where each byte is 8 packed bits. 

SImilarity calculations with SimSIMD are much faster at small fingerprint sizes, like 512, which is what you might use for clustering or diversity picking where you just want lots of similarities calculated quickly. However the calculation time scales with fingerprint size, whereas for sparse arrays it scales with the number of fingerprint bits (which is constant here). So, at large fingerprint sizes - [which have their place](https://www.cambridge.org/engage/chemrxiv/article-details/60c756f8bb8c1a4fa63dc6e2) - it's better to stick with the sparse format. 

So let's try it out. We'll use the LACAN generated molecule dataset from csvbase from [Drug-like LACAN mols on csvbase](https://ljmartin.github.io/blog/34_drug-like-lacan-csvbase.html). 

```python
import pandas as pd
import numpy as np
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator
from scipy import sparse
from joblib import Parallel, delayed

from scipy import sparse
import simsimd
import time

def fast_jaccard(X, Y=None):
    # for sparse fingerprints
    intersect = X.dot(Y.T)
    x_sum = X.sum(axis=1).A1
    y_sum = Y.sum(axis=1).A1
    xx, yy = np.meshgrid(x_sum, y_sum)
    union = ((xx + yy).T - intersect)
    return (intersect / union).toarray() #returns similarity

url = 'https://csvbase.com/ljmartin/random-lacan-1e6'
df = pd.read_csv(url)
nmols = len(df)

def makemols(smis):
    return [Chem.MolFromSmiles(i) for i in smis]

# parallelize mol calculation
# but this is just:
# df['mols'] = df['smiles'].apply(Chem.MolFromSmiles)

o = Parallel(
    n_jobs=8
)(
    delayed(makemols)(subdf) for subdf in np.array_split(df['smiles'], 8) 
)
df['mols'] = np.concatenate(o)

# our fingerprinting function:
# returns list of lists, each sublist
# being the onbits of the respective mol
def make_onbits(mols, fpSize):
    fpgen = rdFingerprintGenerator.GetMorganGenerator(
        radius=radius,
        fpSize=fpSize,
        includeChirality=False,
        useBondTypes=True,
    )

    onbits = [list(fpgen.GetFingerprint(m).GetOnBits()) for m in mols]
    return onbits
    
    
# now the comparison:
# scan over four fingerprint sizes,
# get the onbits, 
# make a sparse fp matrix,
# make a binary fp matrix,
# time jaccard for sparse,
# time jaccard for binary,
# print
for fpSize in [512, 2048, 8192, 32768]:
    
    onbits = Parallel(
        n_jobs=8
    )(delayed(
        make_onbits)(mols, fpSize) for mols in np.array_split(df['mols'], 8) 
     )
    onbits = [item for sublist in onbits for item in sublist]
    
    row_idx = np.repeat(np.arange(nmols), [len(o) for o in onbits])
    col_idx = np.array([item for sublist in onbits for item in sublist])
    
    sparse_fps = sparse.csr_matrix(sparse.coo_matrix(
        (np.ones(len(col_idx)).astype('uint8'),
         (row_idx, col_idx)),
        shape=(max(row_idx)+1, fpSize)))
    
    nb = fpSize // 8
    packed = np.zeros((nmols, nb), dtype=np.uint8)
    np.add.at(packed, (row_idx, col_idx // 8), 128 >> (col_idx % 8))  # big-endian per byte
    bin_fps = packed.view(np.bool_)
    
    before = time.time()
    fast_jaccard(sparse_fps[:100], sparse_fps)
    after = time.time()
    sparse_time = after-before
    
    before = time.time()
    np.asarray(simsimd.cdist(bin_fps[:100], bin_fps, 'jaccard')) #returns distance
    after = time.time()
    simsimd_time = after-before
    
    print(f'{fpSize=} {sparse_time=:.3f}s {simsimd_time=:.3f}s')
```

which looks like this on my machine: 
```
fpSize=512 sparse_time=4.018s simsimd_time=0.382s
fpSize=2048 sparse_time=3.902s simsimd_time=0.783s
fpSize=8192 sparse_time=3.492s simsimd_time=2.839s
fpSize=32768 sparse_time=3.730s simsimd_time=11.336s
```

and here's a standalone function for generating binary fingerprint arrays for SimSIMD: 
```python
def make_fingerprints(smis, fpSize):
    fpgen = rdFingerprintGenerator.GetMorganGenerator(
        radius=radius,
        fpSize=fpSize,
        includeChirality=False,
        useBondTypes=True,
    )
    nmols = len(smis)
    nb = fpSize // 8
    
    ms = [Chem.MolFromSmiles(smi) for smi in smis]
    onbits = [fpgen.GetFingerprint(m).GetOnBits() for m in ms]
    row_idx = np.repeat(np.arange(nmols), [len(o) for o in onbits])
    col_idx = np.concatenate(onbits)
    
    packed = np.zeros((nmols, nb), dtype=np.uint8)
    np.add.at(packed, (row_idx, col_idx // 8), 128 >> (col_idx % 8))  # big-endian per byte

    fps = packed.view(np.bool_)
    return fps

```

or for sparse fingerprint arrays:

```python
def make_fingerprints(smis, fpSize):
    fpgen = rdFingerprintGenerator.GetMorganGenerator(
        radius=radius,
        fpSize=fpSize,
        includeChirality=False,
        useBondTypes=True,
    )
    nmols = len(smis)
    ms = [Chem.MolFromSmiles(smi) for smi in smis]
    onbits = [fpgen.GetFingerprint(m).GetOnBits() for m in ms]
    
    row_idx = np.repeat(np.arange(nmols), [len(o) for o in onbits])
    col_idx = np.array([item for sublist in onbits for item in sublist])
    
    fps = sparse.csr_matrix(sparse.coo_matrix(
        (np.ones(len(col_idx)).astype('uint8'),
         (row_idx, col_idx)),
        shape=(max(row_idx)+1, fpSize)))
    
    return fps
```
