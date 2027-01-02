# Deliberate deviations

- Format: 1
- Upstream: vireoSNP 0.5.9, commit fca4f2c0c724
- Audited: 2027-01-02, 4 rounds
- Not covered: BAM read rewriting and merging, Python packaging, third-party libraries, exact Matplotlib rendering

### VIREO-D001: Random starts and ties
- Reason: determinism
- Output: numeric
- Upstream: NumPy generates random starts and resolves ties.
- Here: Rust uses seeded StdRng streams. Identical seeds need not produce the same starts or labels across languages.

### VIREO-D002: Sparse counts
- Reason: api
- Output: numeric
- Upstream: SciPy sparse arrays and NumPy implement the reductions.
- Here: CountMatrix stores sorted rows with 32-bit coordinates. Floating-point reduction order can differ. The reader accepts real or integer general coordinate matrices and checks count and shape consistency. When a VarTrix file lacks a companion VCF, the row count cannot exceed the larger of 16,777,216 and the file size in bytes. This limits row-pointer allocation from a short header.

### VIREO-D003: Invalid inputs
- Reason: api
- Output: none
- Upstream: Python functions may print a message, raise an exception or stop the process.
- Here: The library uses Option or Result. Programs report failures with nonzero status.

### VIREO-D004: Output compression
- Reason: portability
- Output: formatting
- Upstream: Python launches bgzip or gzip.
- Here: Rust writes ordinary gzip in process for compressed output. BGZF indexing is not provided.

### VIREO-D005: Plots
- Reason: portability
- Output: formatting
- Upstream: Matplotlib and Seaborn control layout and clustering.
- Here: Plotters renders SVG by default. PDF requires optional Cairo. Heatmap clustering and pixel-identical rendering are unsupported.

### VIREO-D006: Simulation scope
- Reason: unsupported
- Output: content
- Upstream: The simulation program can rewrite and combine BAM files.
- Here: Only the barcode tables are implemented.

### VIREO-D007: Parallel execution
- Reason: portability
- Output: numeric
- Upstream: Initializations can run in Python worker processes.
- Here: The optional parallel feature uses Rayon workers with ordered collection.
