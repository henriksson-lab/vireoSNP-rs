# Upstream findings

- Format: 1
- Upstream: vireoSNP 0.5.9, commit fca4f2c0c724
- Audited: 2027-01-02, 4 rounds
- Not covered: BAM read rewriting and merging, Python packaging, third-party libraries, exact Matplotlib rendering

### VIREO-B001: Empty sparse selection fails in SciPy
- Type: numeric
- Effect: crash
- Trigger: rare-valid-input
- Input: user
- Severity: medium
- Security: no
- Evidence: reproduced
- Location: vireoSNP/utils/vireo_base.py:14–18, get_binom_coeff
- Upstream: found in fca4f2c0c724; latest checked: fca4f2c0c724 (2027-01-02); reported: unknown
- Port: fixed

The first 80 variants and 60 cells of the README benchmark have no positive depth. With SciPy 1.15.2 the indexed matrices reach binom as unsupported sparse objects and fitting stops with TypeError. Rust iterates the covered entries and returns an empty coefficient vector.

### VIREO-B002: Omitted trailing FORMAT fields raise IndexError
- Type: validation
- Effect: crash
- Trigger: rare-valid-input
- Input: user
- Severity: medium
- Security: no
- Evidence: read
- Location: vireoSNP/utils/vcf_utils.py:51–64, parse_sample_info
- Upstream: found in fca4f2c0c724; latest checked: fca4f2c0c724 (2027-01-02); reported: unknown
- Port: fixed

For GT:DP a sample can contain just 0/1. Indexing the absent component fails. Rust fills missing trailing fields with a dot.

### VIREO-B003: Long donor names are truncated
- Type: logic
- Effect: wrong-result
- Trigger: rare-valid-input
- Input: user
- Severity: medium
- Security: no
- Evidence: read
- Location: vireoSNP/utils/io_utils.py:98–103, write_donor_id
- Upstream: found in fca4f2c0c724; latest checked: fca4f2c0c724 (2027-01-02); reported: unknown
- Port: fixed

Converting identifiers and pair labels to U100 drops characters after position 100. Distinct names can collapse to one label. Rust retains the full strings.

### VIREO-B004: Compression failures go unnoticed
- Type: error-handling
- Effect: false-success
- Trigger: environment
- Input: local
- Severity: medium
- Security: no
- Evidence: read
- Location: vireoSNP/utils/io_utils.py:170–173, write_donor_id and vireoSNP/utils/vcf_utils.py:288–296, write_VCF
- Upstream: found in fca4f2c0c724; latest checked: fca4f2c0c724 (2027-01-02); reported: unknown
- Port: fixed

Splitting the compression command on whitespace breaks output paths containing spaces. The exit status is ignored. Rust writes compressed streams directly and checks completion.

### VIREO-B005: VCF output path is cut at an interior gzip suffix
- Type: logic
- Effect: wrong-result
- Trigger: option
- Input: option
- Severity: medium
- Security: no
- Evidence: read
- Location: vireoSNP/utils/vcf_utils.py:236–245, write_VCF
- Upstream: found in fca4f2c0c724; latest checked: fca4f2c0c724 (2027-01-02); reported: unknown
- Port: fixed

Splitting at the first .gz can overwrite an unrelated file when the requested name ends in .gz and contains .gz earlier. Rust stages output beside the requested path.

### VIREO-B006: VCF rewriting loses FORMAT metadata
- Type: logic
- Effect: wrong-result
- Trigger: rare-valid-input
- Input: user
- Severity: medium
- Security: no
- Evidence: read
- Location: vireoSNP/utils/vcf_utils.py:248–270, write_VCF
- Upstream: found in fca4f2c0c724; latest checked: fca4f2c0c724 (2027-01-02); reported: unknown
- Port: fixed

Prefix matching can remove ADF when replacing AD. Custom tags can also lose their declarations. Rust matches exact IDs and preserves unrecognized definitions.

### VIREO-B007: VarTrix alone has no default output path
- Type: validation
- Effect: crash
- Trigger: option
- Input: option
- Severity: medium
- Security: no
- Evidence: read
- Location: vireoSNP/vireo.py:96–101
- Upstream: found in fca4f2c0c724; latest checked: fca4f2c0c724 (2027-01-02); reported: unknown
- Port: fixed

Deriving the output directory from the absent cellData option calls abspath on None. Rust uses the supplied input path.

### VIREO-B008: Missing donor configuration reaches range
- Type: validation
- Effect: crash
- Trigger: invalid-option
- Input: option
- Severity: low
- Security: no
- Evidence: read
- Location: vireoSNP/vireo.py:150,187–189
- Upstream: found in fca4f2c0c724; latest checked: fca4f2c0c724 (2027-01-02); reported: unknown
- Port: fixed

Without a donor count or donor file the program tries to build labels with range(None). Rust returns a configuration error.

### VIREO-B009: Generated donor names collide with input names
- Type: logic
- Effect: wrong-result
- Trigger: option
- Input: user
- Severity: medium
- Security: no
- Evidence: read
- Location: vireoSNP/vireo.py:182–185
- Upstream: found in fca4f2c0c724; latest checked: fca4f2c0c724 (2027-01-02); reported: unknown
- Port: fixed

An existing donor1 and a request for two donors can produce a second donor1. Rust skips names already in use.

### VIREO-B010: Bare barcode output filenames fail
- Type: error-handling
- Effect: rejects-valid
- Trigger: option
- Input: option
- Severity: medium
- Security: no
- Evidence: read
- Location: vireoSNP/GTbarcode.py:63–64
- Upstream: found in fca4f2c0c724; latest checked: fca4f2c0c724 (2027-01-02); reported: unknown
- Port: fixed

Creating a directory with an empty name fails for a relative output filename without a directory component. Rust uses the current directory.

### VIREO-B011: Barcode depth selection can use a different INFO tag
- Type: logic
- Effect: wrong-result
- Trigger: rare-valid-input
- Input: user
- Severity: medium
- Security: no
- Evidence: read
- Location: vireoSNP/GTbarcode.py:84–96
- Upstream: found in fca4f2c0c724; latest checked: fca4f2c0c724 (2027-01-02); reported: unknown
- Port: fixed

Looking for DP= inside the INFO string can select MDP instead. Rust matches complete keys.

### VIREO-B012: Barcode output can replace the input or the table
- Type: logic
- Effect: wrong-result
- Trigger: option
- Input: option
- Severity: medium
- Security: no
- Evidence: read
- Location: vireoSNP/GTbarcode.py:104–121
- Upstream: found in fca4f2c0c724; latest checked: fca4f2c0c724 (2027-01-02); reported: unknown
- Port: fixed

The table and figure can resolve to the same destination, or one can name the input. Rust checks the paths before writing.

### VIREO-B013: Rounded pair count can exhaust an odd pool
- Type: integer
- Effect: crash
- Trigger: option
- Input: option
- Severity: medium
- Security: no
- Evidence: read
- Location: simulate/synth_pool.py:56–74, pool_barcodes
- Upstream: found in fca4f2c0c724; latest checked: fca4f2c0c724 (2027-01-02); reported: unknown
- Port: fixed

At rate one, three items round to two pairs and indexing the fourth fails. Rust caps pairs at half the pool size.

### VIREO-B014: Sample identity is inferred from barcode punctuation
- Type: logic
- Effect: crash
- Trigger: rare-valid-input
- Input: user
- Severity: medium
- Security: no
- Evidence: read
- Location: simulate/synth_pool.py:68–69, pool_barcodes
- Upstream: found in fca4f2c0c724; latest checked: fca4f2c0c724 (2027-01-02); reported: unknown
- Port: fixed

Splitting on hyphens fails without a separator and can select the wrong component with multiple separators. Rust retains the original group index.

### VIREO-B015: Final mixture bound is missing
- Type: logic
- Effect: wrong-result
- Trigger: api
- Input: option
- Severity: medium
- Security: no
- Evidence: read
- Location: vireoSNP/utils/bmm_model.py:201,247
- Upstream: found in fca4f2c0c724; latest checked: fca4f2c0c724 (2027-01-02); reported: unknown
- Port: fixed

An exclusive slice drops the last computed bound. A single iteration leaves an empty history. Rust keeps the final bound.

### VIREO-B016: Final ambient likelihood is discarded
- Type: logic
- Effect: wrong-result
- Trigger: option
- Input: option
- Severity: medium
- Security: no
- Evidence: read
- Location: vireoSNP/utils/vireo_doublet.py:182,206, _fit_EM_ambient
- Upstream: found in fca4f2c0c724; latest checked: fca4f2c0c724 (2027-01-02); reported: unknown
- Port: fixed

The likelihood ratio uses a history ending before the final iteration. A one-step fit has no entry. Rust includes the last likelihood.

### VIREO-B017: Ambient null omits alternative donors
- Type: logic
- Effect: wrong-result
- Trigger: option
- Input: option
- Severity: medium
- Security: no
- Evidence: read
- Location: vireoSNP/utils/vireo_doublet.py:196–206, _fit_EM_ambient
- Upstream: found in fca4f2c0c724; latest checked: fca4f2c0c724 (2027-01-02); reported: unknown
- Port: fixed

Every iteration uses the donor with the largest mixture weight. Rust evaluates the single-donor likelihood for each donor and takes the best one.

### VIREO-B018: Variant-specific rates are ignored in ambient fitting
- Type: logic
- Effect: wrong-result
- Trigger: option
- Input: option
- Severity: medium
- Security: no
- Evidence: read
- Location: vireoSNP/utils/vireo_doublet.py:222, predit_ambient
- Upstream: found in fca4f2c0c724; latest checked: fca4f2c0c724 (2027-01-02); reported: unknown
- Port: fixed

Indexing row zero reuses the first variant’s rates for every variant. Rust uses the corresponding row when rates vary by variant.

### VIREO-B019: Cells with no selected counts give undefined weights
- Type: numeric
- Effect: wrong-result
- Trigger: option
- Input: user
- Severity: medium
- Security: no
- Evidence: read
- Location: vireoSNP/utils/vireo_doublet.py:166–167, _fit_EM_ambient
- Upstream: found in fca4f2c0c724; latest checked: fca4f2c0c724 (2027-01-02); reported: unknown
- Port: fixed

Dividing by the total count gives undefined proportions when coverage is zero. Rust returns uniform weights, zero likelihood ratio and infinite variance when requested.

### VIREO-B020: Bulk fitting divides by zero for absent categories
- Type: numeric
- Effect: wrong-result
- Trigger: rare-valid-input
- Input: user
- Severity: medium
- Security: no
- Evidence: read
- Location: vireoSNP/utils/vireo_bulk.py:91
- Upstream: found in fca4f2c0c724; latest checked: fca4f2c0c724 (2027-01-02); reported: unknown
- Port: fixed

An unrepresented category has no weight in either allele sum. Rust retains the existing rate for that category.

### VIREO-B021: Bulk likelihood includes undefined zero-weight terms
- Type: numeric
- Effect: wrong-result
- Trigger: rare-valid-input
- Input: user
- Severity: medium
- Security: no
- Evidence: read
- Location: vireoSNP/utils/vireo_bulk.py:95–96
- Upstream: found in fca4f2c0c724; latest checked: fca4f2c0c724 (2027-01-02); reported: unknown
- Port: fixed

A probability of zero with zero supporting reads contributes zero. Multiplying zero by log zero instead yields NaN. Rust skips those terms.

### VIREO-B022: Bulk likelihood history omits the final score
- Type: logic
- Effect: wrong-result
- Trigger: api
- Input: option
- Severity: medium
- Security: no
- Evidence: read
- Location: vireoSNP/utils/vireo_bulk.py:108
- Upstream: found in fca4f2c0c724; latest checked: fca4f2c0c724 (2027-01-02); reported: unknown
- Port: fixed

The exclusive slice excludes the same likelihood just saved as the final score. Rust retains it in the history.

### VIREO-B023: Extra donor pruning misaligns reference priors
- Type: logic
- Effect: wrong-result
- Trigger: option
- Input: option
- Severity: medium
- Security: no
- Evidence: read
- Location: vireoSNP/utils/vireo_wrap.py:58–62,95–121
- Upstream: found in fca4f2c0c724; latest checked: fca4f2c0c724 (2027-01-02); reported: unknown
- Port: fixed

After pruning, the prior can still have the original donor width or be omitted when the panel has the target width. Rust matches the retained donors to the panel before refitting.

### VIREO-B024: Sample matching can succeed with a missing genotype tag
- Type: validation
- Effect: wrong-result
- Trigger: option
- Input: user
- Severity: medium
- Security: no
- Evidence: read
- Location: vireoSNP/utils/vcf_utils.py:374–408, match_VCF_samples
- Upstream: found in fca4f2c0c724; latest checked: fca4f2c0c724 (2027-01-02); reported: unknown
- Port: fixed

When the requested field is absent throughout, assigning a uniform prior to every call permits arbitrary sample matches. Rust rejects an absent tag.
