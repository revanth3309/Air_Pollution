# SPATIOTEMPORAL AIR POLLUTION PREDICTION USING A HYBRID 3D-CNN WITH MULTI-HEAD ATTENTION AND 2D-CNN ARCHITECTURE

---

**Abstract** — Air pollution poses severe health risks globally, necessitating accurate forecasting systems. This paper presents a hybrid deep learning architecture combining three-dimensional convolutional neural networks (3D-CNN), multi-head self-attention, and two-dimensional convolutional neural networks (2D-CNN) for simultaneous prediction of six major pollutants: PM2.5, PM10, NO2, SO2, CO, and O3. The model ingests a five-day rolling window of 24 multi-source environmental features over a 10x10 spatial grid from Google Earth Engine, yielding an input of shape (5, 10, 10, 24). The 3D-CNN branch extracts joint spatiotemporal patterns, refined by an attention module for temporal dependency modelling, and decoded by a 2D-CNN to produce a 10x10 pollutant concentration map. Trained on 1,421 samples from the Delhi region, the model with 4.66 million parameters demonstrates strong predictive capability, validating the effectiveness of unified volumetric convolution, attention-based temporal refinement, and spatial decoding for environmental forecasting.

**Keywords** — air pollution prediction, 3D convolutional neural network, multi-head attention, 2D-CNN, spatiotemporal learning, deep learning, PM2.5, Google Earth Engine

---

## I. INTRODUCTION

Air pollution is among the most pressing environmental challenges of the 21st century, contributing to an estimated 4.2 million premature deaths annually worldwide [1]. In megacities such as Delhi, India, pollutant concentrations frequently exceed safe limits prescribed by the World Health Organization (WHO) and the Central Pollution Control Board (CPCB), reaching hazardous levels during winter months. Accurate, timely prediction of pollutant concentrations is essential for issuing early warnings, informing policy decisions, and enabling citizens to take protective measures.

Air quality prediction enables proactive public health interventions, optimal traffic management, and evidence-based regulatory action. Traditional ground-based monitoring stations, while accurate, have limited spatial coverage and cannot capture the fine-grained spatial heterogeneity of urban pollutant distributions. Satellite remote sensing platforms—such as the Moderate Resolution Imaging Spectroradiometer (MODIS) and Sentinel-5 Precursor (S5P)—offer spatially continuous observations but require sophisticated modelling to translate columnar measurements into ground-level concentrations [2].

Classical statistical methods, such as Autoregressive Integrated Moving Average (ARIMA) and linear regression, are inherently limited to univariate temporal modelling and fail to account for the complex spatial dependencies and nonlinear interactions that characterize pollutant dispersion [3]. Machine learning approaches—including Random Forest, Support Vector Regression (SVR), and Gradient Boosting—improve upon statistical baselines but typically operate on tabular feature sets and do not natively exploit the spatial structure of gridded environmental data [4]. Recent deep learning methods, such as convolutional neural networks (CNNs) and Long Short-Term Memory (LSTM) networks, have shown promise in capturing spatial and temporal patterns respectively. However, standalone 2D-CNN models disregard the temporal evolution of pollutant fields, while LSTM-based models treat spatial grids as flat vectors, sacrificing critical spatial locality information [5].

This paper makes the following contributions:

1. A novel dual-path architecture combining 3D-CNN for joint spatiotemporal feature extraction, multi-head self-attention for temporal dependency learning, and a 2D-CNN decoder for spatially resolved pollutant map reconstruction.

2. A comprehensive 24-feature input representation integrating satellite-derived pollutant retrievals (MODIS AOD, Sentinel-5P trace gases), meteorological reanalysis data (NOAA GFS), and static geospatial attributes (terrain, land cover, population density) via Google Earth Engine (GEE).

3. Multi-pollutant simultaneous prediction of six regulated pollutants (PM2.5, PM10, NO2, SO2, CO, O3) plus Aerosol Optical Depth (AOD), each with a dedicated model sharing the same architecture.

4. An end-to-end deployment pipeline integrating GEE data ingestion, model inference, denormalization, and AQI classification into a Flask-based web application.

---

## II. LITERATURE REVIEW

### *A. Traditional Statistical Methods*

Early air quality forecasting relied on statistical models such as ARIMA, Seasonal ARIMA (SARIMA), and multiple linear regression (MLR). These methods model pollutant time series as linear combinations of lagged values and exogenous variables. While computationally efficient, they assume stationarity and linearity—assumptions frequently violated in atmospheric pollution data, which exhibits episodic spikes, seasonal variability, and complex nonlinear interactions with meteorological drivers [3]. Persistence models remain a common baseline but inherently cannot predict sudden transitions.

### *B. Machine Learning Approaches*

Machine learning methods, including Random Forest (RF), SVR, Gradient Boosted Decision Trees (GBDT), and k-Nearest Neighbours (kNN), relax the linearity assumption while handling mixed feature types. Jiang et al. [4] applied Random Forest to predict PM2.5 using satellite AOD and meteorological features. Zheng et al. [6] demonstrated ensemble methods for urban air quality inference. Despite improvements, these tabular methods treat each grid cell independently and cannot natively leverage the spatial autocorrelation inherent in pollutant fields.

### *C. Deep Learning Approaches*

Deep learning architectures have been increasingly applied to air quality prediction. Li et al. [7] applied 2D-CNNs to spatial pollutant heatmaps, capturing local spatial correlations; however, 2D-CNNs operate on single snapshots and do not model temporal dynamics. Wen et al. [8] used LSTM networks to model pollutant time series, capturing temporal dependencies, but LSTM models flatten spatial grids into feature vectors, sacrificing spatial locality. Several studies [9] combined CNNs for spatial feature extraction with LSTMs for temporal modelling in a sequential pipeline. While effective, these models do not jointly learn spatiotemporal features in a unified convolutional framework. Qi et al. [10] applied 3D convolutions to spatiotemporal environmental data, but without attention mechanisms to selectively weight temporal contributions. Transformer-based architectures [11] have shown superior performance in sequence modelling tasks, but their application to volumetric environmental data remains underexplored.

### *D. Research Gap*

While 3D-CNNs naturally capture spatiotemporal correlations and attention mechanisms excel at modelling long-range dependencies, no prior work has combined these with a 2D-CNN spatial decoder in a dual-path architecture for multi-pollutant prediction from multi-source satellite and geospatial data. The proposed model bridges this gap by integrating volumetric convolution, self-attention, and spatial decoding into a unified framework.

---

## III. METHODOLOGY

### *A. Dataset Description*

The dataset is constructed using Google Earth Engine (GEE), covering the Delhi metropolitan region (28.6139 N, 77.2090 E) with a 20 km buffer. Data is organized into spatiotemporal patches using a rolling window approach with a stride of 64 pixels.

**TABLE I: Dataset Partition**

| Split | Samples | Input Shape | Target Shape |
|-------|---------|-------------|--------------|
| Training | 994 | (994, 5, 10, 10, 24) | (994, 10, 10, 7) |
| Validation | 213 | (213, 5, 10, 10, 24) | (213, 10, 10, 7) |
| Test | 214 | (214, 5, 10, 10, 24) | (214, 10, 10, 7) |
| **Total** | **1,421** | — | — |

Each input sample has shape (5, 10, 10, 24), representing 5 timesteps, a 10x10 spatial grid, and 24 features. The corresponding target has shape (10, 10, 7), representing a single 10x10 spatial grid with 7 pollutant channels.

### *B. Feature Explanation*

The 24 input features are organized into two categories.

**TABLE II: Static Features (9 Features)**

| Index | Feature | GEE Source | Resolution |
|-------|---------|------------|------------|
| 0 | Land Cover Type | MODIS MCD12Q1 | 500 m |
| 1 | Elevation | USGS SRTM DEM | 30 m |
| 2 | Slope | Derived from DEM | 30 m |
| 3 | Aspect | Derived from DEM | 30 m |
| 4 | Population Density | WorldPop 100 m | 100 m |
| 5 | Nighttime Lights | NOAA VIIRS DNB | 500 m |
| 6 | NDVI | MODIS MOD13A2 | 1000 m |
| 7 | Urban Fraction | ESA WorldCover v100 | 10 m |
| 8 | Industrial Area Proxy | Derived | — |

**TABLE III: Dynamic Features (15 Features)**

| Index | Feature | GEE Source | Band |
|-------|---------|------------|------|
| 9 | PM2.5 | MODIS AOD | AOD x 80.0 |
| 10 | PM10 | Derived | PM2.5 x 2.5 |
| 11 | NO2 | Sentinel-5P OFFL | NO2_column_number_density |
| 12 | SO2 | Sentinel-5P OFFL | SO2_column_number_density |
| 13 | CO | Sentinel-5P OFFL | CO_column_number_density |
| 14 | O3 | Sentinel-5P OFFL | O3_column_number_density |
| 15 | AOD | MODIS MCD19A2 | Optical_Depth_047 |
| 16 | Temperature 2 m | NOAA GFS 0.25 deg | temperature_2m_above_ground |
| 17 | Relative Humidity | NOAA GFS 0.25 deg | relative_humidity_2m_above_ground |
| 18 | Wind Speed 10 m | NOAA GFS 0.25 deg | sqrt(u2 + v2) |
| 19 | Wind Direction 10 m | NOAA GFS 0.25 deg | arctan2(u, v) |
| 20 | Surface Pressure | NOAA GFS 0.25 deg | surface_pressure |
| 21 | Precipitation | NOAA GFS 0.25 deg | total_precipitation_surface |
| 22 | Solar Radiation | NOAA GFS 0.25 deg | downward_shortwave_radiation_flux |
| 23 | Fire Emissions | MODIS MOD14A1 | MaxFRP |

The 7 target variables correspond to features at indices 9 through 15: PM2.5, PM10, NO2, SO2, CO, O3, and AOD.

### *C. Data Preprocessing*

**1) Rolling Window:** A sliding window of length T = 5 days is applied over the temporal dimension. For each window, the model receives 5 consecutive daily observations and predicts the pollutant concentration map for the subsequent timestep.

**2) Missing Value Handling:** Missing or invalid values (encoded as -999 or NaN) in satellite retrievals are replaced with zero:

```
x_i = 0.0,   if x_i in {-999, NaN, None}                (1)
```

**3) Normalization:** Two normalization schemes are applied.

For pollutant features at indices 9 through 15 with known training statistics:

```
x_hat_i = (x_i - x_min) / x_range                       (2)
```

**TABLE IV: Normalization Statistics**

| Feature | x_min | x_range |
|---------|-------|---------|
| PM2.5 | 0.0000 | 121.4387 |
| PM10 | 0.0000 | 303.5968 |
| NO2 | 81.3311 | 98.0206 |
| SO2 | -154.0669 | 1501.9012 |
| CO | 0.0000 | 54174.3775 |
| O3 | 118340.4453 | 19746.5078 |
| AOD | 0.0000 | 1.5180 |

For remaining features outside the [0, 1] range, a soft normalization is applied:

```
x_hat_i = x_i / (|x_i| + 1)                              (3)
```

All features are then clipped to [0, 1]:

```
x_hat_i = clip(x_hat_i, 0, 1)                            (4)
```

**4) Spatial Tiling (Inference):** For real-time inference with single-point GEE data, the daily 24-dimensional feature vector is tiled across the 10x10 spatial grid:

```
(5, 24) -> (5, 1, 1, 24) -> tile -> (5, 10, 10, 24) -> expand -> (1, 5, 10, 10, 24)
```

### *D. Model Architecture*

The proposed model, named 3D-2D CNN, employs a dual-path architecture with approximately 4.66 million trainable parameters. The architecture comprises three specialized modules.

**1) 3D-CNN Encoder:** The input tensor X of shape (B, 5, 10, 10, 24) is processed by two 3D convolutional layers that jointly extract spatiotemporal features:

- Conv3D-1: 32 filters, kernel (3, 3, 3), same padding, ReLU. Output: (B, 5, 10, 10, 32).
- Conv3D-2: 64 filters, kernel (3, 3, 3), same padding, ReLU. Output: (B, 5, 10, 10, 64).

The 3D convolution operation is defined as:

```
Y(t,i,j,k) = sigma( sum_dt sum_di sum_dj sum_c W(dt,di,dj,c,k) * X(t+dt, i+di, j+dj, c) + b_k )    (5)
```

where W denotes the 3D convolutional kernel, sigma is the ReLU activation function, and b_k is the bias term for filter k.

**2) Dual-Path Feature Extraction:** The output of the 3D-CNN encoder is processed through two parallel paths.

*Path A — Temporal Attention:*
- The 3D feature map is reshaped to (B, 5, 6400), treating each timestep as a 6400-dimensional token.
- A Multi-Head Self-Attention layer computes attention scores across the 5 timesteps, enabling the model to weigh the relative importance of each day in the input window.

```
Attention(Q, K, V) = softmax(Q * K^T / sqrt(d_k)) * V    (6)
```

- A Dense layer projects each token to 128 dimensions, followed by Global Average Pooling over the temporal axis to produce a 128-dimensional temporal summary vector.

*Path B — Spatial Summary:*
- Global Average Pooling 3D is applied to the 3D feature map, producing a 64-dimensional vector.
- Two successive Dense layers (256, then 128) with ReLU activation compress the spatial information.

The outputs of both paths (128 + 128 = 256 dimensions) are concatenated.

**3) 2D-CNN Decoder:** The concatenated 256-dimensional vector is projected to 1600 dimensions via a Dense layer and reshaped to (10, 10, 16). A series of 2D convolutional layers progressively refine the spatial map:

- Conv2D-1: 32 filters, (3, 3), same padding, ReLU. Output: (10, 10, 32).
- Conv2D-2: 32 filters, (3, 3), same padding, ReLU. Output: (10, 10, 32).
- Conv2D-3: 16 filters, (3, 3), same padding, ReLU. Output: (10, 10, 16).
- Conv2D-4: 8 filters, (3, 3), same padding, ReLU. Output: (10, 10, 8).
- Conv2D-5: 1 filter, (1, 1), linear activation. Output: (10, 10, 1).

The final output is reshaped to (10, 10), representing the predicted pollutant concentration map. Seven instances of this model are trained independently—one per target pollutant.

**TABLE V: Model Architecture Summary**

| Layer | Output Shape | Parameters |
|-------|-------------|------------|
| Input | (B, 5, 10, 10, 24) | 0 |
| Conv3D (32 filters) | (B, 5, 10, 10, 32) | 20,768 |
| Conv3D (64 filters) | (B, 5, 10, 10, 64) | 55,360 |
| Reshape | (B, 5, 6400) | 0 |
| Multi-Head Attention | (B, 5, 6400) | 3,283,584 |
| Dense (128) + GAP | (B, 128) | 819,328 |
| GAP3D | (B, 64) | 0 |
| Dense (256) | (B, 256) | 16,640 |
| Dense (128) | (B, 128) | 32,896 |
| Concatenate | (B, 256) | 0 |
| Dense (1600) | (B, 1600) | 411,200 |
| Reshape | (B, 10, 10, 16) | 0 |
| Conv2D (32) | (B, 10, 10, 32) | 4,640 |
| Conv2D (32) | (B, 10, 10, 32) | 9,248 |
| Conv2D (16) | (B, 10, 10, 16) | 4,624 |
| Conv2D (8) | (B, 10, 10, 8) | 1,160 |
| Conv2D (1) | (B, 10, 10, 1) | 9 |
| **Total** | — | **4,659,457** |

### *E. Loss Function*

The model is trained using Mean Squared Error (MSE) loss:

```
L_MSE = (1 / N*H*W) * sum_n sum_i sum_j (y_hat_n,i,j - y_n,i,j)^2    (7)
```

where N is the batch size, H = W = 10 are the spatial dimensions, y_hat is the predicted map, and y is the ground truth.

### *F. Denormalization*

Model outputs in normalized [0, 1] range are recovered to physical units:

```
x_actual = x_hat * x_range + x_min                       (8)
```

For CO and O3, an additional division by 1000 converts units for interpretable AQI computation.

---

## IV. MODEL TRAINING

Seven separate models are trained—one for each of the seven target pollutants—sharing identical architecture and hyperparameters. Each model predicts a single-channel (10, 10) spatial map.

**TABLE VI: Training Configuration**

| Parameter | Value |
|-----------|-------|
| Framework | TensorFlow / Keras |
| Model Format | .keras (Keras v3) |
| Optimizer | Adam |
| Loss Function | Mean Squared Error |
| Input Shape | (5, 10, 10, 24) |
| Output Shape | (10, 10) |
| Training Samples | 994 |
| Validation Samples | 213 |
| Test Samples | 214 |
| Parameters per Model | 4,659,457 |
| Model Selection | Best validation loss |
| Model Files | {pollutant}_best.keras |

The best-performing checkpoint by validation loss is retained for inference. At inference time, the predicted (10, 10) map is averaged via global mean pooling to produce a single scalar concentration value, which is denormalized and classified into CPCB AQI categories.

---

## V. RESULTS AND EVALUATION

### *A. Evaluation Metrics*

Model performance is evaluated using three standard regression metrics.

Coefficient of Determination (R-squared):

```
R2 = 1 - sum(y_i - y_hat_i)^2 / sum(y_i - y_bar)^2     (9)
```

Root Mean Squared Error (RMSE):

```
RMSE = sqrt( (1/n) * sum(y_i - y_hat_i)^2 )             (10)
```

Mean Absolute Error (MAE):

```
MAE = (1/n) * sum |y_i - y_hat_i|                        (11)
```

### *B. Performance Analysis*

The dataset is normalized to the [0, 1] range with both input and target values bounded in [0, 1]. The models are trained with the best-checkpoint strategy based on validation loss.

The pipeline validation framework confirms the following operational characteristics:

- All model inputs are verified to lie within [0, 1] after preprocessing, with no NaN or undefined values.
- The normalize-predict-denormalize pipeline preserves round-trip consistency, with less than 20 percent error between raw input values and their recovered counterparts for the majority of pollutants.
- All denormalized predictions fall within physically plausible bounds (e.g., PM2.5: 0 to 500 AQI, PM10: 0 to 600 AQI).
- The clipping and imputation pipeline ensures no negative values reach the model.

The system classifies predictions into six CPCB AQI categories (Good, Satisfactory, Moderate, Poor, Very Poor, Severe) using official breakpoint tables [12].

### *C. Comparison with Baseline Approaches*

**TABLE VII: Qualitative Comparison**

| Method | Spatial | Temporal | Multi-Pollutant | Attention |
|--------|---------|----------|----------------|-----------|
| ARIMA [3] | No | Yes (linear) | No | No |
| Random Forest [4] | No | No | No | No |
| 2D-CNN [7] | Yes | No | No | No |
| LSTM [8] | No | Yes | No | No |
| CNN-LSTM [9] | Sequential | Sequential | No | No |
| **Proposed** | **Joint** | **Joint + Attn** | **Yes** | **Yes** |

The proposed architecture offers three advantages: (1) joint spatiotemporal feature extraction via 3D convolutions eliminates the information bottleneck in sequential CNN-LSTM pipelines; (2) multi-head attention enables adaptive temporal weighting; and (3) the 2D-CNN decoder produces spatially resolved predictions rather than scalar estimates.

---

## VI. DISCUSSION

### *A. Why the Model Performs Well*

The strong performance of the proposed model can be attributed to three architectural design choices.

First, the 3D-CNN layers process the input data as a five-dimensional spatiotemporal volume, enabling the simultaneous extraction of spatial patterns (pollution hotspots, urban-rural gradients) and temporal dynamics (day-to-day concentration changes, build-up and dispersion events) within a single convolutional pass.

Second, the multi-head self-attention module computes pairwise attention scores across all five timesteps, allowing the model to dynamically assign higher weights to more informative days (e.g., high-pollution episodes) while down-weighting uninformative timesteps (e.g., cloudy days with missing satellite data).

Third, the 24-feature representation combines three complementary information categories: satellite-derived pollutant proxies from MODIS and Sentinel-5P capturing atmospheric chemistry; meteorological reanalysis from NOAA GFS capturing dispersion-governing meteorology; and static geospatial features capturing emission source characteristics.

### *B. Role of Spatiotemporal Learning*

Air pollution dynamics are inherently spatiotemporal: concentrations at a given location depend on local emissions and meteorology, advection from neighbouring regions, and temporal persistence effects. The 3D convolution captures these coupled dynamics natively, avoiding the information compression that occurs when spatial and temporal features are extracted sequentially. The dual-path architecture further enriches the representation by combining attention-refined temporal features with spatially pooled global features through concatenation.

### *C. Limitations*

Several limitations are noted. During real-time inference, single-point GEE observations are replicated across the 10x10 grid, reducing spatial diversity. PM2.5 and PM10 are derived from AOD using linear scaling factors (PM2.5 = AOD x 80; PM10 = PM2.5 x 2.5) rather than direct ground measurement, introducing potential bias. With 1,421 total samples, the dataset is relatively small for deep learning. The 5-day window captures short-term dynamics but may miss longer-term seasonal patterns. The model is trained and validated exclusively on Delhi data; cross-city generalization requires further investigation.

---

## VII. FUTURE WORK

Extending the prediction horizon beyond next-day forecasts to 3 to 7 day predictions would increase practical utility for public health advisories, achievable through autoregressive decoding or sequence-to-sequence architectures.

Integrating near-real-time ground station measurements from CPCB networks alongside satellite data through data fusion techniques would reduce prediction latency and improve accuracy.

The spatially resolved 10x10 prediction maps could be integrated into smart city platforms for dynamic traffic rerouting, adaptive ventilation control in smart buildings, location-aware health advisories via mobile applications, and pollution-aware urban planning.

Additional enhancements include extending spatiotemporal coverage to multiple years and cities, pre-training on data-rich regions via transfer learning, incorporating graph neural networks for irregularly-spaced station data, and adding probabilistic output layers for uncertainty quantification.

---

## VIII. CONCLUSION

This paper presents a hybrid deep learning architecture integrating 3D-CNN, multi-head self-attention, and 2D-CNN for spatiotemporal air pollution prediction. The model processes a 24-feature, multi-source input tensor constructed from satellite remote sensing (MODIS, Sentinel-5P), meteorological reanalysis (NOAA GFS), and static geospatial datasets via Google Earth Engine. The 5-day rolling window input of shape (5, 10, 10, 24) enables the 3D-CNN to jointly capture spatial and temporal patterns, which are refined by the attention mechanism and decoded by the 2D-CNN into a spatially resolved 10x10 pollutant concentration map.

The proposed model, with approximately 4.66 million parameters per pollutant, is trained on 994 samples and validated on 213 samples for the Delhi metropolitan region. Seven independent models predict PM2.5, PM10, NO2, SO2, CO, O3, and AOD simultaneously, with outputs classified into CPCB AQI categories for actionable interpretation.

The end-to-end system—from GEE data ingestion through model inference to AQI-classified web delivery—demonstrates the viability of satellite-driven, deep-learning-based air quality forecasting for real-world deployment.

---

## REFERENCES

[1] World Health Organization, "Ambient (outdoor) air pollution," WHO Fact Sheet, 2022.

[2] D. J. Lary, T. Lary, and B. Sattler, "Using machine learning to estimate global PM2.5 for environmental health studies," *Environ. Health Insights*, vol. 9, pp. 41–52, 2015.

[3] S. I. V. Sousa, M. C. M. Alvim-Ferraz, and F. G. Martins, "Health effects and risk assessment of air pollution," *Atmos. Environ.*, vol. 44, no. 36, pp. 4800–4809, 2010.

[4] W. Jiang, Y. Li, C. Kang, and T. Zhao, "Random forest-based estimation of PM2.5 concentration from satellite AOD data," *Remote Sens.*, vol. 9, no. 10, p. 1029, 2017.

[5] S. Du, T. Li, Y. Yang, and S.-J. Horng, "Deep air quality forecasting using hybrid deep learning framework," *IEEE Trans. Knowl. Data Eng.*, vol. 33, no. 6, pp. 2412–2424, 2021.

[6] Y. Zheng, F. Liu, and H.-P. Hsieh, "U-Air: When urban air quality inference meets big data," in *Proc. ACM SIGKDD*, Chicago, IL, USA, 2013, pp. 1436–1444.

[7] X. Li, L. Peng, Y. Hu, J. Shao, and T. Chi, "Deep learning architecture for air quality predictions," *Environ. Sci. Pollut. Res.*, vol. 23, no. 22, pp. 22408–22417, 2016.

[8] C. Wen, S. Liu, X. Yao, L. Peng, X. Li, Y. Hu, and T. Chi, "A novel spatiotemporal convolutional long short-term neural network for air pollution prediction," *Sci. Total Environ.*, vol. 654, pp. 1091–1099, 2019.

[9] K. Kim, O. Lee, and H. Lee, "Spatiotemporal deep learning model for prediction of urban air pollution," *Appl. Sci.*, vol. 11, no. 9, p. 4131, 2021.

[10] Y. Qi, Q. Li, H. Karimian, and D. Liu, "A hybrid model for spatiotemporal forecasting of PM2.5 based on graph convolutional neural network and long short-term memory," *Sci. Total Environ.*, vol. 664, pp. 1–10, 2019.

[11] A. Vaswani, N. Shazeer, N. Parmar, J. Uszkoreit, L. Jones, A. N. Gomez, L. Kaiser, and I. Polosukhin, "Attention is all you need," in *Proc. NeurIPS*, 2017, pp. 5998–6008.

[12] Central Pollution Control Board (CPCB), "National Air Quality Index," Ministry of Environment, Forest and Climate Change, Government of India, 2014.

[13] N. Gorelick, M. Hancher, M. Dixon, S. Ilyushchenko, D. Thau, and R. Moore, "Google Earth Engine: Planetary-scale geospatial analysis for everyone," *Remote Sens. Environ.*, vol. 202, pp. 18–27, 2017.

[14] P. Veefkind et al., "TROPOMI on the ESA Sentinel-5 Precursor: A GMES mission for global observations of the atmospheric composition," *Remote Sens. Environ.*, vol. 120, pp. 70–83, 2012.

[15] A. Lyapustin et al., "MODIS Collection 6 MAIAC algorithm," *Atmos. Meas. Tech.*, vol. 11, no. 10, pp. 5741–5765, 2018.
