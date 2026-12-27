# Revisão das 12 ontologias da 4.4 (família S)

Estado: **por rever e por congelar.** Os ficheiros são `validation/benchmark/ontologies/<dataset>.owl`, gerados por `gerar.py` a partir de `conceitos.csv` e `atributos.csv` (definição publicada e fonte de cada atributo).

**Regra de autoria**, fixada antes de escrever: um grupo só existe se a documentação der aos atributos um título comum ou definições do mesmo tipo. O que não encaixa fica sozinho; não há grupo «outros». Não há limiares, instâncias nem valores do alvo.

**O que o método usa:** só os grupos com 2 ou mais atributos, para propor cortes que combinam variáveis do mesmo conceito. A hierarquia acima dos grupos serve de documentação.

## Validação

`validar.py` (resultado por dataset em `validacao/`): 12 de 12 passam o reasoner HermiT, o *quality gate*, o reconhecimento de todos os atributos, a igualdade entre os grupos lidos e a folha, e a procura de instâncias, limiares e nomes do alvo. Passaram à primeira, sem rondas de correção. Isto prova que são válidas, **não que são úteis**.

## Autoria e independência

- **Autor:** Claude (assistente), a pedido do utilizador, em 2026-12-27. **Revisor:** o utilizador (pendente).
- **Não independente** (Doc. 9 §1): o autor também desenvolveu o método e sabe que ele usa grupos.
- O autor não viu métricas, previsões nem árvores da 4.4; só tempos, memória, contagens e falhas da família P.
- O autor já conhecia os ficheiros: leu cabeçalhos e valores para escrever os dicionários. São datasets públicos e não se pode excluir conhecimento geral de resultados publicados sobre eles.
- **Diferenças face ao Doc. 9:** folhas únicas para os 12 datasets, em vez de uma pasta por dataset; sem `column_alias_map.csv`, porque os nomes não são opacos.

## Grupos

Pergunta para cada grupo: **estes atributos medem mesmo a mesma coisa, segundo a definição publicada?**

### car_evaluation

Fonte: UCI 19, car.names §4 (Bohanec e Rajkovic, 1990). **Risco já declarado no pré-registo:** a classe foi gerada por esta mesma hierarquia. Um ganho aqui pode ser só a OWL a repetir o gerador do rótulo.

| Grupo | Atributos | Porquê |
|---|---|---|
| PriceAspect | `buying`, `maint` | PRICE: overall price (buying, maint) |
| ComfortAspect | `doors`, `persons`, `lug_boot` | COMFORT: comfort (doors, persons, lug_boot) |

Sozinhos: `safety`.

### banknote_authentication

Fonte: UCI 267, Additional Variable Information. Três atributos vêm da imagem transformada; `entropy` vem da imagem original e fica sozinho.

| Grupo | Atributos | Porquê |
|---|---|---|
| WaveletCoefficientStatistic | `variance`, `skewness`, `curtosis` | as três são definidas «of Wavelet Transformed image» |

Sozinhos: `entropy`.

### spambase

Fonte: UCI 94, spambase.DOCUMENTATION §7. Só as três famílias da documentação. O grupo das palavras tem 48 atributos e por isso informa pouco. A documentação diz que `george` e `650` indicam «não spam»; isso é informação sobre o alvo e **ficou de fora**.

| Grupo | Atributos | Porquê |
|---|---|---|
| WordFrequencyMeasure | os 48 atributos `word_freq_*` | «48 attributes of type word_freq_WORD» |
| CharacterFrequencyMeasure | `char_freq_semicolon`, `char_freq_paren`, `char_freq_bracket`, `char_freq_exclamation`, `char_freq_dollar`, `char_freq_hash` | «6 attributes of type char_freq_CHAR» |
| CapitalRunMeasure | `capital_run_length_average`, `capital_run_length_longest`, `capital_run_length_total` | «run-length attributes (55-57) measure the length of sequences of consecutive capital letters» |

Sozinhos: nenhum.

### statlog_vehicle_silhouettes

Fonte: UCI 149, vehicle.doc (DESCRIPTION, ATTRIBUTES). A divisão momentos/heurísticas é da documentação. As subdivisões são minhas, a partir das fórmulas publicadas.

| Grupo | Atributos | Porquê |
|---|---|---|
| SecondOrderMoment | `scatter_ratio`, `scaled_variance_major_axis`, `scaled_variance_minor_axis`, `scaled_radius_of_gyration` | fórmulas com momento de 2.ª ordem, variância ou inércia sobre os eixos |
| ThirdOrderMoment | `skewness_about_major_axis`, `skewness_about_minor_axis` | fórmulas «3rd order moment» |
| FourthOrderMoment | `kurtosis_about_minor_axis`, `kurtosis_about_major_axis` | fórmulas «4th order moment» |
| AreaLengthMeasure | `compactness`, `circularity`, `distance_circularity`, `elongatedness` | as quatro fórmulas comparam a área com o quadrado de um comprimento |
| AxisProportion | `pr_axis_aspect_ratio`, `max_length_aspect_ratio` | ASPECT RATIO: quociente entre duas dimensões perpendiculares |
| RectangularityMeasure | `pr_axis_rectangularity`, `max_length_rectangularity` | RECTANGULARITY: área sobre o retângulo de duas dimensões perpendiculares |

Sozinhos: `radius_ratio`, `hollows_ratio`.

### online_shoppers_purchasing_intention

Fonte: UCI 468, Additional Variable Information (Sakar et al., 2019). Categorias de páginas e métricas Google Analytics são da documentação. É minha a decisão de juntar as três variáveis de data, e também sistema operativo com navegador.

| Grupo | Atributos | Porquê |
|---|---|---|
| AdministrativePageActivity | `Administrative`, `Administrative_Duration` | categoria Administrative: número de páginas e tempo |
| InformationalPageActivity | `Informational`, `Informational_Duration` | categoria Informational: número de páginas e tempo |
| ProductPageActivity | `ProductRelated`, `ProductRelated_Duration` | categoria Product Related: número de páginas e tempo |
| WebAnalyticsMetric | `BounceRates`, `ExitRates`, `PageValues` | «metrics measured by Google Analytics for each page» |
| VisitDate | `SpecialDay`, `Month`, `Weekend` | as três descrevem a data da visita (proximidade de dia especial, fim de semana, mês) |
| ClientSoftware | `OperatingSystems`, `Browser` | sistema operativo e navegador do visitante |

Sozinhos: `Region`, `TrafficType`, `VisitorType`.

### dry_bean

Fonte: UCI 602, Dry_Bean_Dataset.txt (Koklu e Ozkan, 2020). A separação 12 dimensões / 4 formas é da documentação; a subdivisão das 12 é minha, pelas definições. `EquivDiameter` ficou com as áreas porque se define pela área, embora seja um comprimento.

| Grupo | Atributos | Porquê |
|---|---|---|
| ShapeFactorFeature | `ShapeFactor1`, `ShapeFactor2`, `ShapeFactor3`, `ShapeFactor4` | «4 shape forms»: ShapeFactor1 a ShapeFactor4 |
| AreaMeasure | `Area`, `ConvexArea`, `EquivDiameter` | área em píxeis, ou diâmetro do círculo com a mesma área |
| LengthMeasure | `Perimeter`, `MajorAxisLength`, `MinorAxisLength` | o valor é um comprimento: contorno ou eixo |
| ElongationMeasure | `AspectRatio`, `Eccentricity` | relação entre os dois eixos, ou excentricidade da elipse |
| FillRatio | `Extent`, `Solidity` | razão de píxeis entre o grão e uma figura que o contém |
| RoundnessMeasure | `Roundness`, `Compactness` | Roundness (4piA)/(P^2); Compactness «measures the roundness of an object» |

Sozinhos: nenhum.

### steel_plates_faults

Fonte: UCI 198, Faults27x7_var (só nomes; sem definições publicadas). **A mais fraca:** não há definições publicadas; os grupos vêm só das palavras dos nomes.

| Grupo | Atributos | Porquê |
|---|---|---|
| BoundingCoordinate | `X_Minimum`, `X_Maximum`, `Y_Minimum`, `Y_Maximum` | nomes X/Y com Minimum/Maximum |
| AreaMeasure | `Pixels_Areas`, `LogOfAreas`, `SigmoidOfAreas` | nomes com «Areas» |
| PerimeterMeasure | `X_Perimeter`, `Y_Perimeter` | nomes com «Perimeter» |
| LuminosityMeasure | `Sum_of_Luminosity`, `Minimum_of_Luminosity`, `Maximum_of_Luminosity`, `Luminosity_Index` | nomes com «Luminosity» |
| SteelGrade | `TypeOfSteel_A300`, `TypeOfSteel_A400` | nomes «TypeOfSteel_» |
| EdgesMeasure | `Edges_Index`, `Edges_X_Index`, `Edges_Y_Index` | nomes «Edges_…_Index» |
| OutsideMeasure | `Outside_X_Index`, `Outside_Global_Index` | nomes «Outside_…_Index» |
| LogExtentMeasure | `Log_X_Index`, `Log_Y_Index` | nomes «Log_X_Index» e «Log_Y_Index» |

Sozinhos: `Length_of_Conveyer`, `Steel_Plate_Thickness`, `Empty_Index`, `Square_Index`, `Orientation_Index`.

### image_segmentation

Fonte: UCI 50, segmentation.names §7. Os grupos seguem as remissões da documentação («see 6», «see 17»). Pus `intensity_mean` com R, G e B porque é a média dos três.

| Grupo | Atributos | Porquê |
|---|---|---|
| RegionPosition | `region_centroid_col`, `region_centroid_row` | coluna e linha do píxel central da região |
| LineDensity | `short_line_density_5`, `short_line_density_2` | contagens do mesmo extrator de linhas de comprimento 5 |
| VerticalEdgeContrast | `vedge_mean`, `vedge_sd` | contraste horizontal, «vertical edge detector»: média e desvio |
| HorizontalEdgeContrast | `hedge_mean`, `hedge_sd` | contraste vertical, «horizontal line detection»: média e desvio |
| RgbLevel | `intensity_mean`, `rawred_mean`, `rawblue_mean`, `rawgreen_mean` | médias de R, G e B e a sua média (R+G+B)/3 |
| ColourExcess | `exred_mean`, `exblue_mean`, `exgreen_mean` | «measure the excess red / blue / green» |
| HsvComponent | `value_mean`, `saturation_mean`, `hue_mean` | «3-d nonlinear transformation of RGB» (17 a 19) |

Sozinhos: `region_pixel_count`.

### bank_marketing

Fonte: UCI 222, bank-names.txt §7 (Moro et al., 2011). Os títulos «client data» e «last contact» são da documentação. É minha a divisão dos dados do cliente em pessoais e financeiros.

| Grupo | Atributos | Porquê |
|---|---|---|
| PersonalProfile | `age`, `job`, `marital`, `education` | dados da pessoa: idade, profissão, estado civil, instrução |
| FinancialPosition | `default`, `balance`, `housing`, `loan` | saldo em euros, incumprimento de crédito e empréstimos |
| LastContact | `contact`, `day`, `month` | título «related with the last contact of the current campaign» |
| PreviousCampaignHistory | `pdays`, `previous`, `poutcome` | as três definições referem a campanha anterior |

Sozinhos: `campaign`.

### rice_cammeo_osmancik

Fonte: UCI 545, Additional Variable Information (Cinar e Koklu, 2019). Grupos pelas definições publicadas; excentricidade e `Extent` ficam sozinhos.

| Grupo | Atributos | Porquê |
|---|---|---|
| AreaMeasure | `Area`, `Convex_Area` | o valor é uma área em píxeis |
| LengthMeasure | `Perimeter`, `Major_Axis_Length`, `Minor_Axis_Length` | o valor é um comprimento: contorno ou eixo |

Sozinhos: `Eccentricity`, `Extent`.

### phishing_websites

Fonte: UCI 327, Phishing Websites Features.docx (Mohammad et al., 2012). Os quatro grupos são os quatro títulos da documentação, sem alterações.

| Grupo | Atributos | Porquê |
|---|---|---|
| AddressBarFeature | `having_IP_Address`, `URL_Length`, `Shortining_Service`, `having_At_Symbol`, `double_slash_redirecting`, `Prefix_Suffix`, `having_Sub_Domain`, `SSLfinal_State`, `Domain_registeration_length`, `Favicon`, `port`, `HTTPS_token` | título «Address Bar based Features» |
| AbnormalFeature | `Request_URL`, `URL_of_Anchor`, `Links_in_tags`, `SFH`, `Submitting_to_email`, `Abnormal_URL` | título «Abnormal Based Features» |
| HtmlJavascriptFeature | `Redirect`, `on_mouseover`, `RightClick`, `popUpWidnow`, `Iframe` | título «HTML and JavaScript based Features» |
| DomainFeature | `age_of_domain`, `DNSRecord`, `web_traffic`, `Page_Rank`, `Google_Index`, `Links_pointing_to_page`, `Statistical_report` | título «Domain based Features» |

Sozinhos: nenhum.

### magic_gamma_telescope

Fonte: UCI 159, magic04.names §4 e §7 (Bock et al., 2004). A documentação descreve a elipse e a assimetria; juntar `fAsym` aos terceiros momentos, e `fAlpha` a `fDist`, é decisão minha.

| Grupo | Atributos | Porquê |
|---|---|---|
| EllipseExtent | `fLength`, `fWidth` | eixos maior e menor da elipse |
| LightContent | `fSize`, `fConc`, `fConc1` | soma dos píxeis e frações dessa soma nos mais brilhantes |
| ImageAsymmetry | `fAsym`, `fM3Long`, `fM3Trans` | assimetria e raízes dos terceiros momentos ao longo dos eixos |
| SourceGeometry | `fAlpha`, `fDist` | ângulo e distância em relação à origem |

Sozinhos: nenhum.
