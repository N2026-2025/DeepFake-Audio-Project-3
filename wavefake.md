
|                                                                   |                                                      |                                                                                                                                                                                   |                                                                                                                                                      |
| ----------------------------------------------------------------- | ---------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------- |
| [**++WaveFake++**](https://zenodo.org/records/5642694) *(Zenodo)* | **CC BY 4.0** *(Uso comercial libre con atribución)* | Más de **117.000 clips** (\~196 horas) en **Inglés y Japonés** generados con 7 arquitecturas neuronales (*MelGAN, Parallel WaveGAN, WaveGlow, HiFi-GAN*, etc.) frente a voz real. | **Proyecto Audio QA / Vocoders:** Excelente para comparar la huella espectral y calidad física (LUFS/planitud) entre distintos vocoders comerciales. |


--- ### 3. Single-Command Execution Once your OCI environment variables (`OCI_NAMESPACE`, `OCI_REGION`, `OCI_BUCKET`, `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`) are exported, run: ```bash python src/ingest_wavefake\_[oci.py](http://oci.py) --max-records 500 --batch-size 100

1\. Identidad del Proyecto y Foco Profesional

• Nombre del Proyecto: Commercial Voice & Vocoder Quality Data Lakehouse (WaveFake + OCI)
• Rol Objetivo Único: Data Engineer (con especialización en Datos No Estructurados & Audio QA Pipelines).
• Empresas Objetivo:
	• En Rosario: Globant, Endava, WAIA (soluciones de voz e IA local) y Apex America.
	• En el Exterior (Remoto USD): Deepgram, AssemblyAI, ElevenLabs, Besimple AI y SoundHound.
• Nivel de Madurez Tecnológica (TRL): TRL 7 – 8 (Sistema completo desplegado sobre infraestructura real de nube con Terraform, idempotencia verificada, contratos de datos automatizados y observabilidad).
• Gobernanza y Licencia Comercial: Utiliza WaveFake bajo licencia CC BY 4.0, lo que habilita legalmente tanto su uso en entornos corporativos como su comercialización directa como servicio B2B o SaaS para PyMEs y productoras, sin restricciones no comerciales (NC).

2. Evaluación Integral bajo Metodología STAR (Técnica + Económica)


S — Situación (El Problema Real)

Las empresas que desarrollan agentes de voz (Voice AI), plataformas de doblaje o sistemas de atención telefónica procesan decenas de miles de horas de audio generadas por distintos motores neuronales (MelGAN, HiFi-GAN, Parallel WaveGAN, WaveGlow). Almacenar esos archivos crudos en la nube dispara los costos operativos, mientras que entrenar modelos con audios defectuosos (saturados por clipeo, con silencios muertos o fuera de norma de sonoridad) degrada la calidad del producto final.

T — Tarea (Tu Objetivo como Data Engineer)

Construir un pipeline de ingeniería de datos en la nube capaz de ingestar en streaming flujos masivos de audio bajo licencia comercial abierta, auditar su calidad física según estándares internacionales de broadcast, descartar el archivo pesado y persistir telemetría analítica gobernada y consultable por SQL.

A — Acción (Lo que Implementaste en Código)

1\. Infraestructura Cloud como Código: Aprovisionamiento del Data Lakehouse en Oracle Cloud Infrastructure (OCI Object Storage - región sa-saopaulo-1) mediante Terraform con bloqueo de acceso público y versionado.
2. Motor de Procesamiento DSP en Streaming: Pipeline en Python (Polars, pyloudnorm, librosa) que procesa el dataset WaveFake (CC BY 4.0) al vuelo sin llenar el disco local, midiendo sonoridad integrada (ITU-R BS.1770 LUFS), rango dinámico (Crest Factor), clipeo digital y planitud espectral por arquitectura de vocoder.
3. Calidad e Idempotencia de Producción: Validación estricta mediante contratos de datos con Pandera, aislamiento automático en tablas de cuarentena para muestras corruptas, deduplicación por huella criptográfica SHA-256 contra el bucket remoto y exportación en formato columnar Parquet (ZSTD) con reportes JSON de observabilidad.

R — Resultado (Ganancia Técnica y Económica Verificable)


Dimensión	Logro Concreto	Impacto Medible / Cálculo Real
Ganancia Técnica (Almacenamiento)	Compresión extrema de datos no estructurados a formato columnar Parquet (ZSTD).	Reducción de >500x en tamaño en disco al pasar de audio float32 a telemetría tabular consultable con DuckDB directamente sobre OCI.
Ganancia Técnica (Gobernanza)	Pipeline 100% idempotente, auditado por hash SHA-256 y libre de restricciones legales (CC BY 4.0).	0% de registros duplicados en re-ejecuciones y aislamiento automático del 100% de muestras fuera de norma física (< 0.4s o clipeo).
Ganancia Monetaria (Infraestructura Cloud)	Eliminación del almacenamiento pasivo de audio crudo en nube (ref. AWS S3 / OCI Standard \~$0,023 USD/GB-mes).	Baja el costo mensual de guardar 100.000 horas de audio de \~$264 USD/mes a menos de $0,50 USD/mes (ahorro neto del \~99,8%).
Ganancia Monetaria (Cómputo GPU y QA)	Filtrado previo de muestras defectuosas antes del entrenamiento (ref. GPU \~$1,10 USD/hora) y automatización de auditoría.	Evita desperdiciar \~$33 USD por cada corrida de 200 horas de GPU al descartar un \~15% de audio defectuoso y reemplaza horas de revisión manual ($15–$40 USD/hora en el exterior).


3. Checklist de Todo lo que Tiene que Tener este Repositorio en GitHub

Para que cualquier Tech Lead confirme en 2 minutos que este proyecto tiene nivel de producción, asegurate de incluir estas 6 carpetas/archivos:
1\. terraform/main.tf -&gt; El código que crea el bucket en OCI.
2. src/ingest\_wavefake\_oci.py -&gt; El script de ingesta streaming + DSP + Pandera + OCI.
3. src/query\_wavefake\_oci.py -&gt; Un script corto en DuckDB que consulta el bucket y muestra el ranking de calidad por vocoder (HiFi-GAN vs MelGAN vs voz humana).
4. tests/test\_dsp\_metrics.py -&gt; Pruebas unitarias con pytest usando ondas sinusoidales y ruido sintético para probar matemáticamente el cálculo de LUFS y clipeo.
5. docs/adr/001-oci-parquet-over-raw-audio.md -&gt; El documento de decisión de arquitectura explicando por qué elegiste OCI + Parquet ZSTD frente a guardar WAV crudos.
6. README.md -&gt; La portada con el diagrama de arquitectura, la tabla STAR de arriba, la mención explícita a la licencia comercial CC BY 4.0 y capturas reales de la terminal.
Si




**2. Con** `WaveFake` **(Licencia Comercial** `CC BY 4.0`**)**

- **El ataque real que modela:** **Suplantación mediante múltiples motores neuronales (*Multi-Vocoder Spoofing*)**. El atacante genera audios usando distintos sintetizadores (HiFi-GAN, MelGAN, WaveGlow, Parallel WaveGAN) para producir notas de voz falsas de directivos (*CEO Fraud*) o contenido multimedia apócrifo.
- **El producto comercial vendible:** **API de Verificación de Autenticidad para Tesorería y Medios (**`Voice Authenticity Gate`**)**.
  - *A quién se lo vendés:* Empresas medianas/grandes (para verificar audios de WhatsApp de directivos pidiendo transferencias urgentes) y medios de comunicación / productoras.
  - *Qué hace el producto:* Evalúa la huella espectral (`spectral_flatness`, rango dinámico y LUFS) del archivo recibido y devuelve un puntaje de riesgo técnico junto con su firma SHA-256 antes de liberar un pago o publicar un audio.

---