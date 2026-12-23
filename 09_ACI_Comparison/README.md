# Matched comparison for 24 SFRC beams

These calculations support Section 5.2 and Supplementary Tables S31–S32. The 24 beams from Singh and Jain [9] represent 12 mixtures within one experimental study. Each beam has equal weight.

## Recalculate the tables

Run `python compare.py` here with Python 3.9 or later. Only the Python standard library is needed. The script reads `inputs.csv` and `held_out.csv` and rewrites the following two files.

- `beam_results.csv` reports intermediate quantities, lower-bound and Eq. (4.8) estimates, the signed errors of these two calculations, and the four mean held-out predictions per beam. The unit of force is kN.
- `summary.csv` reports metrics for all 24 beams and for each strength class (N and M). The first nine rows reproduce Table S32. A positive signed error means overestimation. The mean ratio averages individual ratios of measured to estimated capacity. The coefficient of variation uses the sample standard deviation.

## Source data and matching

The SFRC v1.1 workbook contains SFRC-R012 records SFRC-0066 through SFRC-0089 in rows 67–90 of Data. The specimen ID identifies the beam in Table 4 of Singh and Jain [9]. The mixture code links that row to the companion prisms in Table 2. The four crimped-fiber mixtures in that paper are outside this 24-beam subset.

- `fc_beam_MPa` is the reported concrete compressive strength of each SFRC beam. The lower bound is 0.29 × √(fc_beam) × b × d / 1000. Width and effective depth are in mm.
- `v_test_MPa` is the rounded experimental shear stress in Table 4. Multiplication by bd/1000 gives the workbook value `V_test_kN` for every beam. The test used unequal shear spans of 875 and 595 mm, so half the applied point load is inappropriate.
- `prism_id` and `f150_MPa` give the test series and the mean residual flexural strength at L/150, or 3.6 mm, of two companion prisms. Both beams in each mixture share that mean. This point value does not determine the area under the load–deflection curve.
- `control_I_MPa` and `control_II_MPa` give the two nonfibrous controls for strength class N (A-I, A-II) or M (J-I, J-II). The mean is a proxy for plain-concrete compressive strength. The mixtures differ in water–cement ratio and aggregate content.

## Calculation choices

Equation (4.5a) in ACI 544.4R-18 [14] gives the residual tensile strength as 0.37 × f150. The calculation evaluates the SI right-hand side of Eq. (4.8) under zero normal stress with a concrete partial factor of 1, as in the worked example on pp. 17–18. The size factor is min(2, 1 + √(200/d)). The archived longitudinal reinforcement ratio is 2.70%. A separate calculation uses 2.67% from the original paper.

The plain-concrete tensile strengths were unavailable. The baseline assumes the tensile-to-compressive ratio of 0.10 used in the worked example. This is an illustrative assumption. The alternative estimate follows Eq. (9) of [S1] for the relevant strength range. It uses the class control mean minus 8 MPa as a proxy for characteristic compressive strength. A further sensitivity calculation combines that estimate with a 2% reinforcement cap.

This analysis evaluates the equation as illustrated in the guide. It does not apply a separate minimum resistance check or certify that any beam meets the design requirements. In particular, the 12 M-series beams exceed the guide’s compressive strength limit for use of the lower bound. The remaining 12 have no verified area-based 75% ratio in the tabulated companion results.

## Comparison with the models

`held_out.csv` contains one row for each of the 166 beam–split test occurrences. Split numbers run from 1 to 25. All four columns give predicted capacity in kN. Scores are calculated after averaging the 4–11 observations per beam. Other beams from the same study can enter the training sets. The residual measurements are used only for Eq. (4.8).

To repeat model fitting, install the dependencies in [requirements.txt](../requirements.txt) and run the commands below from this folder. Use the archived v1.1 RC and SFRC workbooks in their original row order. Replace the example paths with their locations. The RF calculation uses the training code in this repository and checks Tables S1 and S21. The Group 2 XGB calculation uses an independent implementation of the estimator and checks Tables S26, S27 and S29. See [README_XGB.md](README_XGB.md) for software versions, checks and the native estimator option.

```bash
python reproduce_rf.py --rc /path/to/RC_Shear_Database_Public_v1.1.xlsx --sfrc /path/to/SFRC_Shear_Database_Public_v1.1.xlsx --out rf.csv
python reproduce_subset.py --rc /path/to/RC_Shear_Database_Public_v1.1.xlsx --sfrc /path/to/SFRC_Shear_Database_Public_v1.1.xlsx --engine independent --out run_independent
```

Join the resulting RF and XGB beam averages to `beam_results.csv` by record ID. The group and method are encoded in the column names. The scores for this study are descriptive and do not measure generalization to unseen studies.

## Sources

- [9] B. Singh and K. Jain, ACI Structural Journal 111 (2014), 1191–1202. Tables 1, 2 and 4 and Fig. 2. https://doi.org/10.14359/51686969
- [14] ACI Committee 544, Guide to Design with Fiber-Reinforced Concrete, ACI 544.4R-18 (2018), pp. 15 and 17–18. https://www.concrete.org/store/productdetail.aspx?ItemID=544418
- [S1] J.M. Bairán, N. Tošić and A. de la Fuente, Materials and Structures 54 (2021), 185. https://doi.org/10.1617/s11527-021-01773-z
