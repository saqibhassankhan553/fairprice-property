import json
import streamlit as st
import streamlit.components.v1 as components
import pandas as pd
import numpy as np
import altair as alt
import joblib
from pathlib import Path

st.set_page_config(page_title="FairPrice Property · Dubai price estimator", page_icon="🏙️", layout="wide")

HERE = Path(__file__).resolve().parent
MODELS = HERE.parent / "models"

# ---------------------------------------------------------------- languages
ORDER = ["ur","ar","hi","bn","fa","zh","es","fr","de","ru","pt","tr","id","ja","ko","it","ps"]
RAW = {
"Dubai property price estimator": "دبئی پراپرٹی قیمت کا تخمینہ | مقدّر أسعار عقارات دبي | दुबई प्रॉपर्टी मूल्य अनुमान | দুবাই সম্পত্তির মূল্য অনুমান | برآورد قیمت ملک در دبی | 迪拜房产价格估算 | Estimador de precios inmobiliarios de Dubái | Estimateur de prix immobiliers à Dubaï | Immobilienpreis-Schätzer für Dubai | Оценка цен на недвижимость Дубая | Estimador de preços de imóveis em Dubai | Dubai emlak fiyat tahmini | Perkiraan harga properti Dubai | ドバイ不動産価格の見積もり | 두바이 부동산 가격 추정기 | Stima dei prezzi immobiliari di Dubai | د دوبي د ملکیت د بیې اټکل",
"AI model": "اے آئی ماڈل | نموذج ذكاء اصطناعي | एआई मॉडल | এআই মডেল | مدل هوش مصنوعی | AI 模型 | Modelo de IA | Modèle IA | KI-Modell | ИИ-модель | Modelo de IA | Yapay zeka modeli | Model AI | AIモデル | AI 모델 | Modello IA | د AI ماډل",
"AI property valuation · Dubai": "اے آئی پراپرٹی ویلیو ایشن · دبئی | تقييم العقارات بالذكاء الاصطناعي · دبي | एआई प्रॉपर्टी मूल्यांकन · दुबई | এআই সম্পত্তি মূল্যায়ন · দুবাই | ارزیابی ملک با هوش مصنوعی · دبی | AI 房产估值 · 迪拜 | Valoración inmobiliaria con IA · Dubái | Évaluation immobilière par IA · Dubaï | KI-Immobilienbewertung · Dubai | Оценка недвижимости с ИИ · Дубай | Avaliação imobiliária com IA · Dubai | Yapay zeka emlak değerlemesi · Dubai | Penilaian properti AI · Dubai | AI不動産査定 · ドバイ | AI 부동산 평가 · 두바이 | Valutazione immobiliare con IA · Dubai | د AI ملکیت ارزونه · دوبی",
"Know the true value of a": "جانیں اصل قیمت | اعرف القيمة الحقيقية لـ | जानिए असली कीमत | জানুন প্রকৃত মূল্য | ارزش واقعی را بدانید | 了解真实价值： | Conoce el valor real de una | Découvrez la vraie valeur d'un bien à | Erfahren Sie den wahren Wert einer Immobilie in | Узнайте реальную стоимость | Descubra o valor real de um imóvel em | Gerçek değerini öğrenin: | Ketahui nilai sebenarnya | 本当の価値を知る： | 진짜 가치를 확인하세요: | Scopri il vero valore di una proprietà a | رښتینې ارزښت وپېژنئ",
"Dubai property": "دبئی کی پراپرٹی | عقار في دبي | दुबई की प्रॉपर्टी | দুবাইয়ের সম্পত্তি | ملک در دبی | 迪拜房产 | Dubái | Dubaï | Dubai | недвижимости в Дубае | Dubai | Dubai mülkü | properti Dubai | ドバイの物件 | 두바이 부동산 | Dubai | په دوبي کې ملکیت",
"Choose a community, a property type and a size, and see a fair market price in seconds. Then explore Dubai on an interactive 3D map with real buildings.": "علاقہ، پراپرٹی کی قسم اور سائز چنیں اور سیکنڈوں میں مناسب مارکیٹ قیمت دیکھیں۔ پھر انٹرایکٹو 3D نقشے پر دبئی دیکھیں۔ | اختر المنطقة ونوع العقار والمساحة لترى السعر العادل في ثوانٍ، ثم استكشف دبي على خريطة ثلاثية الأبعاد تفاعلية. | इलाका, प्रॉपर्टी का प्रकार और साइज़ चुनें और सेकंडों में उचित बाज़ार कीमत देखें। फिर इंटरैक्टिव 3D मैप पर दुबई देखें। | এলাকা, সম্পত্তির ধরন ও আকার বেছে নিন এবং কয়েক সেকেন্ডে ন্যায্য বাজারমূল্য দেখুন। তারপর ইন্টারঅ্যাকটিভ 3D মানচিত্রে দুবাই ঘুরে দেখুন। | منطقه، نوع ملک و متراژ را انتخاب کنید و در چند ثانیه قیمت منصفانه بازار را ببینید. سپس دبی را روی نقشه سه‌بعدی تعاملی کاوش کنید. | 选择社区、房产类型和面积，几秒内即可看到合理的市场价格。然后在交互式 3D 地图上探索迪拜。 | Elige una zona, un tipo de propiedad y un tamaño y mira un precio de mercado justo en segundos. Después explora Dubái en un mapa 3D interactivo. | Choisissez un quartier, un type de bien et une surface pour voir un prix de marché équitable en quelques secondes. Explorez ensuite Dubaï sur une carte 3D interactive. | Wählen Sie Viertel, Immobilientyp und Größe und sehen Sie in Sekunden einen fairen Marktpreis. Entdecken Sie dann Dubai auf einer interaktiven 3D-Karte. | Выберите район, тип недвижимости и площадь и за секунды увидите справедливую рыночную цену. Затем изучите Дубай на интерактивной 3D-карте. | Escolha uma região, o tipo de imóvel e o tamanho e veja um preço justo de mercado em segundos. Depois explore Dubai num mapa 3D interativo. | Bir bölge, mülk türü ve boyut seçin; saniyeler içinde adil piyasa fiyatını görün. Sonra Dubai'yi etkileşimli 3D haritada keşfedin. | Pilih kawasan, jenis properti, dan ukuran, lalu lihat harga pasar yang wajar dalam hitungan detik. Setelah itu jelajahi Dubai di peta 3D interaktif. | エリア、物件タイプ、広さを選ぶと、数秒で適正な市場価格がわかります。その後、インタラクティブな3Dマップでドバイを探索できます。 | 지역, 부동산 유형, 면적을 선택하면 몇 초 만에 적정 시장 가격을 볼 수 있습니다. 이후 인터랙티브 3D 지도에서 두바이를 둘러보세요. | Scegli una zona, un tipo di immobile e una superficie e vedi un prezzo di mercato equo in pochi secondi. Poi esplora Dubai su una mappa 3D interattiva. | سیمه، د ملکیت ډول او اندازه وټاکئ او په څو ثانیو کې عادلانه بیه وګورئ. بیا په 3D نقشه کې دوبي وپلټئ.",
"Get my estimate": "میرا تخمینہ دیکھیں | احصل على تقديري | मेरा अनुमान देखें | আমার অনুমান দেখুন | برآورد من را ببین | 获取我的估价 | Ver mi estimación | Obtenir mon estimation | Meine Schätzung ansehen | Получить оценку | Ver minha estimativa | Tahminimi al | Lihat perkiraan saya | 見積もりを見る | 내 추정가 보기 | Vedi la mia stima | زما اټکل ترلاسه کړئ",
"Explore the map": "نقشہ دیکھیں | استكشف الخريطة | मैप देखें | মানচিত্র দেখুন | کاوش نقشه | 探索地图 | Explorar el mapa | Explorer la carte | Karte erkunden | Открыть карту | Explorar o mapa | Haritayı keşfet | Jelajahi peta | 地図を見る | 지도 보기 | Esplora la mappa | نقشه وګورئ",
"Dubai communities": "دبئی کے علاقے | مناطق دبي | दुबई के इलाके | দুবাইয়ের এলাকা | محله‌های دبی | 迪拜社区 | zonas de Dubái | quartiers de Dubaï | Viertel in Dubai | районов Дубая | regiões de Dubai | Dubai bölgesi | kawasan Dubai | ドバイのエリア | 두바이 지역 | zone di Dubai | د دوبي سیمې",
"estimates within 20%": "تخمینے 20٪ کے اندر | تقديرات ضمن 20٪ | अनुमान 20% के भीतर | অনুমান ২০%-এর মধ্যে | برآوردها در ۲۰٪ | 估价误差在 20% 内 | estimaciones dentro del 20 % | estimations à moins de 20 % | Schätzungen innerhalb von 20 % | оценок в пределах 20% | estimativas dentro de 20% | tahminler %20 içinde | perkiraan dalam 20% | 20%以内の見積もり | 20% 이내 추정 | stime entro il 20% | اټکلونه په ۲۰٪ کې",
"typical error": "عام غلطی | الخطأ المعتاد | सामान्य त्रुटि | সাধারণ ত্রুটি | خطای معمول | 典型误差 | error típico | erreur typique | typischer Fehler | типичная ошибка | erro típico | tipik hata | galat umum | 一般的な誤差 | 일반 오차 | errore tipico | عادي تېروتنه",
"R² score": "R² اسکور | معامل R² | R² स्कोर | R² স্কোর | امتیاز R² | R² 得分 | puntuación R² | score R² | R²-Wert | показатель R² | pontuação R² | R² skoru | skor R² | R²スコア | R² 점수 | punteggio R² | R² نمره",
"Enter property details": "پراپرٹی کی تفصیل درج کریں | أدخل تفاصيل العقار | प्रॉपर्टी की जानकारी भरें | সম্পত্তির তথ্য দিন | مشخصات ملک را وارد کنید | 输入房产信息 | Introduce los datos de la propiedad | Saisissez les détails du bien | Objektdaten eingeben | Введите данные объекта | Informe os dados do imóvel | Mülk bilgilerini girin | Masukkan detail properti | 物件情報を入力 | 부동산 정보 입력 | Inserisci i dati dell'immobile | د ملکیت جزئیات ولیکئ",
"Choose the community, property type (apartment or villa) and size in sqft. Extras like view are optional.": "علاقہ، پراپرٹی کی قسم (اپارٹمنٹ یا ولا) اور سائز مربع فٹ میں چنیں۔ ویو جیسی چیزیں اختیاری ہیں۔ | اختر المنطقة ونوع العقار (شقة أو فيلا) والمساحة بالقدم المربع. الإضافات مثل الإطلالة اختيارية. | इलाका, प्रॉपर्टी का प्रकार (अपार्टमेंट या विला) और साइज़ वर्ग फ़ुट में चुनें। व्यू जैसी चीज़ें वैकल्पिक हैं। | এলাকা, সম্পত্তির ধরন (অ্যাপার্টমেন্ট বা ভিলা) ও আকার বর্গফুটে বেছে নিন। ভিউয়ের মতো বিষয় ঐচ্ছিক। | منطقه، نوع ملک (آپارتمان یا ویلا) و متراژ را به فوت مربع انتخاب کنید. موارد اضافی مانند منظره اختیاری است. | 选择社区、房产类型（公寓或别墅）和面积（平方英尺）。景观等附加项为可选。 | Elige la zona, el tipo (apartamento o villa) y el tamaño en pies². Los extras, como la vista, son opcionales. | Choisissez le quartier, le type (appartement ou villa) et la surface en pi². Les options comme la vue sont facultatives. | Viertel, Typ (Wohnung oder Villa) und Größe in sqft wählen. Extras wie Aussicht sind optional. | Выберите район, тип (квартира или вилла) и площадь в кв. футах. Дополнительные параметры, например вид, не обязательны. | Escolha a região, o tipo (apartamento ou vila) e o tamanho em pés². Extras como a vista são opcionais. | Bölgeyi, mülk türünü (daire veya villa) ve boyutu (sqft) seçin. Manzara gibi ekstralar isteğe bağlıdır. | Pilih kawasan, jenis (apartemen atau vila), dan ukuran dalam sqft. Tambahan seperti pemandangan bersifat opsional. | エリア、タイプ（アパートまたはヴィラ）、広さ（平方フィート）を選択。眺望などの追加項目は任意です。 | 지역, 유형(아파트 또는 빌라), 면적(제곱피트)을 선택하세요. 전망 등 추가 항목은 선택 사항입니다. | Scegli zona, tipo (appartamento o villa) e superficie in piedi quadrati. Gli extra, come la vista, sono facoltativi. | سیمه، د ملکیت ډول (اپارتمان یا ویلا) او اندازه په مربع فټ وټاکئ. لکه لید نور شیان اختیاري دي.",
"Get an instant price": "فوری قیمت حاصل کریں | احصل على سعر فوري | तुरंत कीमत पाएँ | তাৎক্ষণিক মূল্য পান | قیمت فوری بگیرید | 即时获得价格 | Obtén un precio al instante | Obtenez un prix instantané | Sofort den Preis erhalten | Мгновенная цена | Receba o preço na hora | Anında fiyat alın | Dapatkan harga instan | すぐに価格がわかる | 즉시 가격 확인 | Ottieni subito il prezzo | سمدلاسه بیه ترلاسه کړئ",
"The estimate updates automatically as you change details. No button is needed.": "تفصیل بدلتے ہی تخمینہ خود بخود بدل جاتا ہے۔ کسی بٹن کی ضرورت نہیں۔ | يتحدث التقدير تلقائيًا عند تغيير التفاصيل. لا حاجة إلى زر. | जानकारी बदलते ही अनुमान अपने-आप अपडेट होता है। किसी बटन की ज़रूरत नहीं। | তথ্য বদলালেই অনুমান নিজে থেকে আপডেট হয়। কোনো বোতামের দরকার নেই। | با تغییر مشخصات، برآورد خودکار به‌روز می‌شود. نیازی به دکمه نیست. | 修改信息后估价会自动更新，无需点击按钮。 | La estimación se actualiza sola al cambiar los datos. No hace falta pulsar nada. | L'estimation se met à jour automatiquement. Aucun bouton n'est nécessaire. | Die Schätzung aktualisiert sich automatisch bei jeder Änderung. Kein Button nötig. | Оценка обновляется автоматически при изменении данных. Кнопка не нужна. | A estimativa atualiza automaticamente ao mudar os dados. Não é preciso botão. | Bilgileri değiştirdikçe tahmin otomatik güncellenir. Düğmeye gerek yok. | Perkiraan diperbarui otomatis saat detail diubah. Tidak perlu tombol. | 入力を変えると見積もりが自動で更新されます。ボタンは不要です。 | 정보를 바꾸면 추정가가 자동으로 갱신됩니다. 버튼이 필요 없습니다. | La stima si aggiorna automaticamente quando cambi i dati. Nessun pulsante necessario. | کله چې جزئیات بدل کړئ اټکل پخپله تازه کیږي. هیڅ تڼۍ ته اړتیا نشته.",
"Review the analysis": "تجزیہ دیکھیں | راجع التحليل | विश्लेषण देखें | বিশ্লেষণ দেখুন | تحلیل را ببینید | 查看分析 | Revisa el análisis | Consultez l'analyse | Analyse ansehen | Изучите анализ | Veja a análise | Analizi inceleyin | Tinjau analisis | 分析を確認 | 분석 보기 | Consulta l'analisi | تحلیل وګورئ",
"See what raises or lowers the price, compare areas, plan a mortgage and explore the map.": "دیکھیں کیا قیمت بڑھاتا یا گھٹاتا ہے، علاقوں کا موازنہ کریں، مارگیج کا حساب لگائیں اور نقشہ دیکھیں۔ | اكتشف ما يرفع السعر أو يخفضه، وقارن المناطق، وخطط للتمويل العقاري، واستكشف الخريطة. | देखें क्या कीमत बढ़ाता या घटाता है, इलाकों की तुलना करें, मॉर्गेज की योजना बनाएँ और मैप देखें। | কী দাম বাড়ায় বা কমায় দেখুন, এলাকা তুলনা করুন, ঋণের হিসাব করুন এবং মানচিত্র ঘুরে দেখুন। | ببینید چه چیزی قیمت را بالا یا پایین می‌برد، محله‌ها را مقایسه کنید، وام مسکن را برنامه‌ریزی کنید و نقشه را ببینید. | 了解哪些因素影响价格，比较不同社区，规划房贷并探索地图。 | Mira qué sube o baja el precio, compara zonas, planifica una hipoteca y explora el mapa. | Voyez ce qui fait monter ou baisser le prix, comparez les quartiers, simulez un prêt et explorez la carte. | Sehen Sie, was den Preis steigert oder senkt, vergleichen Sie Viertel, planen Sie eine Finanzierung und erkunden Sie die Karte. | Узнайте, что повышает или снижает цену, сравните районы, рассчитайте ипотеку и изучите карту. | Veja o que sobe ou baixa o preço, compare regiões, planeje um financiamento e explore o mapa. | Fiyatı neyin artırıp düşürdüğünü görün, bölgeleri karşılaştırın, kredi planlayın ve haritayı keşfedin. | Lihat apa yang menaikkan atau menurunkan harga, bandingkan kawasan, rencanakan KPR, dan jelajahi peta. | 価格を上げ下げする要因を確認し、エリアを比較し、ローンを試算し、地図を探索できます。 | 가격을 올리고 내리는 요인을 보고, 지역을 비교하고, 대출을 계획하고, 지도를 탐색하세요. | Scopri cosa fa salire o scendere il prezzo, confronta le zone, pianifica un mutuo ed esplora la mappa. | وګورئ څه بیه لوړوي یا ټیټوي، سیمې پرتله کړئ، د پور پلان جوړ کړئ او نقشه وپلټئ.",
"Your property": "آپ کی پراپرٹی | عقارك | आपकी प्रॉपर्टी | আপনার সম্পত্তি | ملک شما | 您的房产 | Tu propiedad | Votre bien | Ihre Immobilie | Ваш объект | Seu imóvel | Mülkünüz | Properti Anda | あなたの物件 | 내 부동산 | La tua proprietà | ستاسو ملکیت",
"Property valuation": "پراپرٹی ویلیو ایشن | تقييم العقار | प्रॉपर्टी मूल्यांकन | সম্পত্তি মূল্যায়ন | ارزیابی ملک | 房产估值 | Valoración de la propiedad | Évaluation du bien | Immobilienbewertung | Оценка недвижимости | Avaliação do imóvel | Mülk değerlemesi | Penilaian properti | 物件の査定 | 부동산 평가 | Valutazione dell'immobile | د ملکیت ارزونه",
"Step 1 · Location": "مرحلہ 1 · مقام | الخطوة 1 · الموقع | चरण 1 · स्थान | ধাপ ১ · অবস্থান | مرحله ۱ · موقعیت | 第1步 · 位置 | Paso 1 · Ubicación | Étape 1 · Emplacement | Schritt 1 · Lage | Шаг 1 · Расположение | Passo 1 · Localização | Adım 1 · Konum | Langkah 1 · Lokasi | ステップ1 · 場所 | 1단계 · 위치 | Passo 1 · Posizione | لومړی ګام · موقعیت",
"Step 2 · Property type": "مرحلہ 2 · پراپرٹی کی قسم | الخطوة 2 · نوع العقار | चरण 2 · प्रॉपर्टी का प्रकार | ধাপ ২ · সম্পত্তির ধরন | مرحله ۲ · نوع ملک | 第2步 · 房产类型 | Paso 2 · Tipo de propiedad | Étape 2 · Type de bien | Schritt 2 · Immobilientyp | Шаг 2 · Тип недвижимости | Passo 2 · Tipo de imóvel | Adım 2 · Mülk türü | Langkah 2 · Jenis properti | ステップ2 · 物件タイプ | 2단계 · 부동산 유형 | Passo 2 · Tipo di immobile | دویم ګام · د ملکیت ډول",
"Step 3 · Size and age": "مرحلہ 3 · سائز اور عمر | الخطوة 3 · المساحة والعمر | चरण 3 · साइज़ और उम्र | ধাপ ৩ · আকার ও বয়স | مرحله ۳ · متراژ و سن بنا | 第3步 · 面积与房龄 | Paso 3 · Tamaño y antigüedad | Étape 3 · Surface et âge | Schritt 3 · Größe und Alter | Шаг 3 · Площадь и возраст | Passo 3 · Tamanho e idade | Adım 3 · Boyut ve yaş | Langkah 3 · Ukuran dan usia | ステップ3 · 広さと築年数 | 3단계 · 면적과 연식 | Passo 3 · Dimensione ed età | دریم ګام · اندازه او عمر",
"Step 4 · Additional details (optional)": "مرحلہ 4 · اضافی تفصیلات (اختیاری) | الخطوة 4 · تفاصيل إضافية (اختياري) | चरण 4 · अतिरिक्त जानकारी (वैकल्पिक) | ধাপ ৪ · অতিরিক্ত তথ্য (ঐচ্ছিক) | مرحله ۴ · جزئیات بیشتر (اختیاری) | 第4步 · 附加信息（可选） | Paso 4 · Detalles adicionales (opcional) | Étape 4 · Détails supplémentaires (facultatif) | Schritt 4 · Weitere Angaben (optional) | Шаг 4 · Дополнительно (необязательно) | Passo 4 · Detalhes adicionais (opcional) | Adım 4 · Ek ayrıntılar (isteğe bağlı) | Langkah 4 · Detail tambahan (opsional) | ステップ4 · 追加情報（任意） | 4단계 · 추가 정보 (선택) | Passo 4 · Dettagli aggiuntivi (facoltativo) | څلورم ګام · نور جزئیات (اختیاري)",
"Apartment": "اپارٹمنٹ | شقة | अपार्टमेंट | অ্যাপার্টমেন্ট | آپارتمان | 公寓 | Apartamento | Appartement | Wohnung | Квартира | Apartamento | Daire | Apartemen | アパート | 아파트 | Appartamento | اپارتمان",
"Villa": "ولا | فيلا | विला | ভিলা | ویلا | 别墅 | Villa | Villa | Villa | Вилла | Vila | Villa | Vila | ヴィラ | 빌라 | Villa | ویلا",
"Area (sqft)": "رقبہ (مربع فٹ) | المساحة (قدم²) | क्षेत्रफल (वर्ग फ़ुट) | আয়তন (বর্গফুট) | متراژ (فوت مربع) | 面积（平方英尺） | Superficie (pies²) | Surface (pi²) | Fläche (sqft) | Площадь (кв. фут) | Área (pés²) | Alan (sqft) | Luas (sqft) | 面積（平方フィート） | 면적(제곱피트) | Superficie (piedi²) | ساحه (مربع فټ)",
"Year built": "تعمیر کا سال | سنة البناء | निर्माण वर्ष | নির্মাণের বছর | سال ساخت | 建成年份 | Año de construcción | Année de construction | Baujahr | Год постройки | Ano de construção | Yapım yılı | Tahun dibangun | 築年 | 준공 연도 | Anno di costruzione | د جوړیدو کال",
"Floors in the building": "عمارت کی منزلیں | عدد طوابق المبنى | इमारत में मंज़िलें | ভবনের তলা সংখ্যা | تعداد طبقات ساختمان | 楼栋总层数 | Plantas del edificio | Étages du bâtiment | Stockwerke im Gebäude | Этажей в здании | Andares do prédio | Binadaki kat sayısı | Jumlah lantai gedung | 建物の階数 | 건물 층수 | Piani dell'edificio | د ودانۍ پوړونه",
"Your floor": "آپ کی منزل | طابقك | आपकी मंज़िल | আপনার তলা | طبقه شما | 所在楼层 | Tu planta | Votre étage | Ihr Stockwerk | Ваш этаж | Seu andar | Katınız | Lantai Anda | 該当階 | 해당 층 | Il tuo piano | ستاسو پوړ",
"Price per sqft": "فی مربع فٹ قیمت | السعر لكل قدم² | प्रति वर्ग फ़ुट कीमत | প্রতি বর্গফুট মূল্য | قیمت هر فوت مربع | 每平方英尺价格 | Precio por pie² | Prix par pi² | Preis pro sqft | Цена за кв. фут | Preço por pé² | Sqft başına fiyat | Harga per sqft | 平方フィート単価 | 제곱피트당 가격 | Prezzo per piede² | د مربع فټ بیه",
"Estimated range": "تخمینی حد | النطاق التقديري | अनुमानित दायरा | আনুমানিক পরিসর | بازه برآوردی | 估价区间 | Rango estimado | Fourchette estimée | Geschätzte Spanne | Диапазон оценки | Faixa estimada | Tahmini aralık | Kisaran perkiraan | 見積もり範囲 | 추정 범위 | Intervallo stimato | اټکل شوې حد",
"about 20% either side": "دونوں طرف تقریباً 20٪ | حوالي 20٪ لكل جانب | दोनों ओर लगभग 20% | উভয় দিকে প্রায় ২০% | حدود ۲۰٪ در هر طرف | 上下约 20% | alrededor del 20 % por cada lado | environ 20 % de chaque côté | etwa 20 % nach beiden Seiten | около 20% в обе стороны | cerca de 20% para cada lado | her iki yana yaklaşık %20 | sekitar 20% di kedua sisi | 上下に約20% | 위아래 약 20% | circa il 20% per lato | په هره خوا شاوخوا ۲۰٪",
"Community rank": "علاقے کی درجہ بندی | ترتيب المنطقة | इलाके की रैंक | এলাকার র‍্যাঙ্ক | رتبه محله | 社区排名 | Puesto de la zona | Rang du quartier | Rang des Viertels | Место района | Posição da região | Bölge sırası | Peringkat kawasan | エリア順位 | 지역 순위 | Posizione della zona | د سیمې درجه",
"1 = most expensive": "1 = سب سے مہنگا | 1 = الأغلى | 1 = सबसे महँगा | ১ = সবচেয়ে দামি | ۱ = گران‌ترین | 1 = 最贵 | 1 = el más caro | 1 = le plus cher | 1 = am teuersten | 1 = самый дорогой | 1 = o mais caro | 1 = en pahalı | 1 = termahal | 1 = 最も高い | 1 = 가장 비쌈 | 1 = il più caro | 1 = تر ټولو ګران",
"Monthly mortgage": "ماہانہ قسط | القسط الشهري | मासिक किस्त | মাসিক কিস্তি | قسط ماهانه | 月供 | Cuota hipotecaria mensual | Mensualité du prêt | Monatliche Rate | Ежемесячный платёж | Parcela mensal | Aylık taksit | Cicilan bulanan | 月々の返済額 | 월 상환액 | Rata mensile del mutuo | میاشتنی قسط",
"Insights": "تجزیات | رؤى | जानकारियाँ | অন্তর্দৃষ্টি | بینش‌ها | 洞察 | Información | Analyses | Einblicke | Аналитика | Insights | Analizler | Wawasan | インサイト | 인사이트 | Approfondimenti | لید",
"Price analysis": "قیمت کا تجزیہ | تحليل السعر | कीमत विश्लेषण | মূল্য বিশ্লেষণ | تحلیل قیمت | 价格分析 | Análisis de precio | Analyse du prix | Preisanalyse | Анализ цены | Análise de preço | Fiyat analizi | Analisis harga | 価格分析 | 가격 분석 | Analisi del prezzo | د بیې تحلیل",
"Price drivers": "قیمت کے عوامل | عوامل السعر | कीमत के कारक | মূল্যের কারণ | عوامل قیمت | 价格因素 | Factores de precio | Facteurs de prix | Preistreiber | Факторы цены | Fatores de preço | Fiyat etkenleri | Faktor harga | 価格要因 | 가격 요인 | Fattori di prezzo | د بیې عوامل",
"Compare": "موازنہ | مقارنة | तुलना | তুলনা | مقایسه | 对比 | Comparar | Comparer | Vergleichen | Сравнить | Comparar | Karşılaştır | Bandingkan | 比較 | 비교 | Confronta | پرتله",
"Mortgage": "مارگیج | التمويل العقاري | मॉर्गेज | বন্ধকী ঋণ | وام مسکن | 房贷 | Hipoteca | Prêt immobilier | Finanzierung | Ипотека | Financiamento | Konut kredisi | KPR | 住宅ローン | 주택담보대출 | Mutuo | د کور پور",
"Gallery": "گیلری | المعرض | गैलरी | গ্যালারি | گالری | 图库 | Galería | Galerie | Galerie | Галерея | Galeria | Galeri | Galeri | ギャラリー | 갤러리 | Galleria | ګالري",
"About": "تعارف | حول | परिचय | সম্পর্কে | درباره | 关于 | Acerca de | À propos | Über | О проекте | Sobre | Hakkında | Tentang | 概要 | 소개 | Info | په اړه",
"Estimated price": "تخمینی قیمت | السعر التقديري | अनुमानित कीमत | আনুমানিক মূল্য | قیمت برآوردی | 估价 | Precio estimado | Prix estimé | Geschätzter Preis | Оценочная цена | Preço estimado | Tahmini fiyat | Perkiraan harga | 見積もり価格 | 추정 가격 | Prezzo stimato | اټکل شوې بیه",
"Low": "کم | الأدنى | न्यूनतम | সর্বনিম্ন | کمینه | 最低 | Mín. | Bas | Niedrig | Мин. | Mín. | Düşük | Rendah | 下限 | 최저 | Min. | ټیټ",
"High": "زیادہ | الأعلى | अधिकतम | সর্বোচ্চ | بیشینه | 最高 | Máx. | Haut | Hoch | Макс. | Máx. | Yüksek | Tinggi | 上限 | 최고 | Max. | لوړ",
"Illustrative photo": "نمائشی تصویر | صورة توضيحية | उदाहरण फ़ोटो | উদাহরণ ছবি | عکس نمونه | 示意图 | Foto ilustrativa | Photo illustrative | Symbolfoto | Иллюстрация | Foto ilustrativa | Temsili fotoğraf | Foto ilustrasi | イメージ写真 | 예시 사진 | Foto illustrativa | بېلګه انځور",
"Dubai price map": "دبئی قیمتوں کا نقشہ | خريطة أسعار دبي | दुबई कीमत मैप | দুবাই মূল্য মানচিত্র | نقشه قیمت دبی | 迪拜价格地图 | Mapa de precios de Dubái | Carte des prix de Dubaï | Dubai-Preiskarte | Карта цен Дубая | Mapa de preços de Dubai | Dubai fiyat haritası | Peta harga Dubai | ドバイ価格マップ | 두바이 가격 지도 | Mappa dei prezzi di Dubai | د دوبي د بیو نقشه",
"Property type shown on the map": "نقشے پر دکھائی گئی پراپرٹی کی قسم | نوع العقار المعروض على الخريطة | मैप पर दिखाया गया प्रॉपर्टी प्रकार | মানচিত্রে দেখানো সম্পত্তির ধরন | نوع ملک نمایش‌داده‌شده روی نقشه | 地图显示的房产类型 | Tipo de propiedad en el mapa | Type de bien affiché sur la carte | Auf der Karte gezeigter Immobilientyp | Тип недвижимости на карте | Tipo de imóvel no mapa | Haritada gösterilen mülk türü | Jenis properti di peta | 地図に表示する物件タイプ | 지도에 표시할 유형 | Tipo di immobile sulla mappa | په نقشه کې د ملکیت ډول",
"Estimate only, not a valuation.": "صرف تخمینہ ہے، سرکاری ویلیو ایشن نہیں۔ | تقدير فقط وليس تقييمًا رسميًا. | केवल अनुमान, आधिकारिक मूल्यांकन नहीं। | শুধু অনুমান, আনুষ্ঠানিক মূল্যায়ন নয়। | فقط برآورد است، ارزیابی رسمی نیست. | 仅为估算，并非正式估值。 | Solo una estimación, no una tasación. | Simple estimation, pas une expertise officielle. | Nur eine Schätzung, kein Gutachten. | Только оценка, не официальная экспертиза. | Apenas uma estimativa, não uma avaliação oficial. | Yalnızca tahmindir, resmi ekspertiz değildir. | Hanya perkiraan, bukan penilaian resmi. | 概算であり、正式な鑑定ではありません。 | 추정치일 뿐 공식 감정이 아닙니다. | Solo una stima, non una perizia. | یوازې اټکل دی، رسمي ارزونه نه ده.",
"View": "ویو | الإطلالة | व्यू | ভিউ | منظره | 景观 | Vista | Vue | Aussicht | Вид | Vista | Manzara | Pemandangan | 眺望 | 전망 | Vista | لید",
"Furnishing": "فرنشنگ | التأثيث | फ़र्निशिंग | আসবাবপত্র | مبلمان | 家具配置 | Amueblado | Ameublement | Möblierung | Меблировка | Mobília | Eşya durumu | Perabot | 家具 | 가구 | Arredamento | فرنیچر",
"Condition": "حالت | الحالة | स्थिति | অবস্থা | وضعیت | 状态 | Estado | État | Zustand | Состояние | Condição | Durum | Kondisi | 状態 | 상태 | Condizione | حالت",
"Parking spaces": "پارکنگ | مواقف السيارات | पार्किंग | পার্কিং | پارکینگ | 车位 | Plazas de parking | Places de parking | Stellplätze | Парковочные места | Vagas de garagem | Otopark | Tempat parkir | 駐車場 | 주차 공간 | Posti auto | پارکنګ",
"Chiller included": "چلر شامل ہے | التبريد المركزي مشمول | चिलर शामिल | চিলার অন্তর্ভুক্ত | چیلر شامل است | 含中央空调费 | Chiller incluido | Climatisation incluse | Chiller inklusive | Чиллер включён | Chiller incluído | Chiller dahil | Termasuk chiller | チラー込み | 칠러 포함 | Chiller incluso | چیلر شامل دی",
"Newer than the data the model learned from": "یہ ماڈل کے ڈیٹا سے نیا ہے | أحدث من البيانات التي تعلم منها النموذج | मॉडल के डेटा से नया | মডেলের ডেটার চেয়ে নতুন | جدیدتر از داده‌های مدل | 比模型学习的数据更新 | Más reciente que los datos del modelo | Plus récent que les données du modèle | Neuer als die Trainingsdaten | Новее данных модели | Mais recente que os dados do modelo | Modelin verisinden daha yeni | Lebih baru dari data model | モデルのデータより新しい | 모델 데이터보다 최신 | Più recente dei dati del modello | د ماډل له معلوماتو نوی",
"The price is calculated as if built in": "قیمت اس طرح نکالی گئی جیسے تعمیر ہوئی ہو | السعر محسوب كما لو بُني في | कीमत ऐसे निकाली गई जैसे निर्माण हुआ हो | দাম হিসাব করা হয়েছে যেন নির্মিত হয়েছে | قیمت طوری محاسبه شده که گویی ساخت | 价格按建成于以下年份计算 | El precio se calcula como si se hubiera construido en | Le prix est calculé comme si construit en | Der Preis wird berechnet, als wäre gebaut | Цена рассчитана как для постройки | O preço é calculado como se construído em | Fiyat şu yılda yapılmış gibi hesaplanır | Harga dihitung seolah dibangun pada | 価格は次の年に建築されたものとして計算 | 가격은 다음 연도에 지어진 것으로 계산 | Il prezzo è calcolato come se costruito nel | بیه داسې محاسبه شوې لکه چې جوړ شوی وي",
"Built by": "تیار کنندہ | من تطوير | निर्माता | নির্মাতা | ساخته‌شده توسط | 开发者 | Creado por | Réalisé par | Entwickelt von | Автор | Criado por | Geliştiren | Dibuat oleh | 制作 | 제작 | Creato da | جوړونکی",
}
LANGS = {"en":"English","ur":"اردو","ar":"العربية","hi":"हिन्दी","bn":"বাংলা","fa":"فارسی","zh":"中文","es":"Español","fr":"Français","de":"Deutsch","ru":"Русский","pt":"Português","tr":"Türkçe","id":"Bahasa Indonesia","ja":"日本語","ko":"한국어","it":"Italiano","ps":"پښتو"}
RTL = {"ur","ar","fa","ps"}
TR = {}
for _k, _v in RAW.items():
    _p = [x.strip() for x in _v.split(" | ")]
    assert len(_p) == len(ORDER), (_k, len(_p))
    for _l, _t in zip(ORDER, _p):
        TR.setdefault(_l, {})[_k] = _t


def T(text):
    """Translate an English UI string into the chosen language (falls back to English)."""
    return TR.get(st.session_state.get("lang", "en"), {}).get(text, text)



# ----------------------------------------------------------------------------- photos
def unsplash(pid, w=1800):
    return f"https://images.unsplash.com/photo-{pid}?auto=format&fit=crop&w={w}&q=80"


def pexels(pid, w=1600):
    return f"https://images.pexels.com/photos/{pid}/pexels-photo-{pid}.jpeg?auto=compress&cs=tinysrgb&w={w}"


# free-licence photos (Unsplash License / Pexels License). They illustrate Dubai and property types.
SKY = {
    "night": unsplash("1661630804516-10393c1bb0a8"),
    "sunset": unsplash("1661630802936-5ff15855cd1f"),
    "marina": unsplash("1768463852068-cc277b8baf35"),
    "marina_sunset": unsplash("1768463852017-921060ff24fe"),
    "palm": unsplash("1675535805966-332ec529e40c"),
    "bay": unsplash("1621073831231-faa453d28112"),
    "burj": unsplash("1745750434535-5943ef2fd31a"),
    "downtown": unsplash("1519774097905-a937f6c552e6"),
    "panorama": unsplash("1553337546-017c3075360c"),
    "tower": unsplash("1635756777463-b05b12985959"),
}
VILLAS = [pexels(30781823), pexels(28586202), pexels(35361403), pexels(38875037)]
INTERIORS = [pexels(13201477), pexels(9760216), pexels(19399818)]
MARINA_TOWERS = [pexels(15317952), pexels(3769312), pexels(4612748), pexels(30506406)]
CREDITS = (
    "Photos: Sirav Talwar, Leon Macapagal, Dawid Tkocz, Labib Jaffar, Mohamed Reshad, Ameer Basheer, Tom Chen, Nathan John (Unsplash); "
    "aksinfo7 universe, Jonathan Borba, Alef Morais, Manas Dutta, Felipe Hueb, Gustavo Galeano Maz, Denys Gromov, Asi Si (Pexels). "
    "Photos are illustrative and do not show the exact property."
)


def community_photo(name):
    n = name.lower()
    if "marina" in n or "jbr" in n or "jumeirah beach" in n:
        return SKY["marina_sunset"]
    if "downtown" in n or "burj" in n:
        return SKY["burj"]
    if "palm" in n:
        return SKY["palm"]
    if "business bay" in n:
        return SKY["bay"]
    pool = [SKY["night"], SKY["sunset"], SKY["panorama"], SKY["downtown"], SKY["tower"], SKY["bay"], SKY["marina"]]
    return pool[sum(ord(ch) for ch in name) % len(pool)]


st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=Playfair+Display:wght@600;700;800&display=swap');
html, body, [class*="css"], .stApp {font-family: 'Inter', 'Segoe UI', sans-serif;}
#MainMenu, footer, header {visibility: hidden;}
.stApp{background:radial-gradient(640px 440px at 6% 4%,rgba(79,140,255,.26),transparent 66%),radial-gradient(600px 440px at 98% 8%,rgba(255,190,80,.30),transparent 66%),radial-gradient(660px 480px at 92% 62%,rgba(32,201,170,.20),transparent 66%),radial-gradient(620px 480px at 4% 78%,rgba(150,110,255,.20),transparent 66%),linear-gradient(180deg,#f8faff 0%,#edf2fc 100%)}
@media (min-width:801px){.stApp{background:url("data:image/svg+xml,%3Csvg%20xmlns%3D%22http%3A//www.w3.org/2000/svg%22%20width%3D%221600%22%20height%3D%22260%22%20viewBox%3D%220%200%201600%20260%22%20fill%3D%22%2314336b%22%20fill-opacity%3D%220.05%22%3E%3Crect%20x%3D%220%22%20y%3D%22162%22%20width%3D%2244%22%20height%3D%2278%22/%3E%3Crect%20x%3D%2246%22%20y%3D%2263%22%20width%3D%2228%22%20height%3D%22177%22/%3E%3Crect%20x%3D%2259%22%20y%3D%2237%22%20width%3D%222%22%20height%3D%2226%22/%3E%3Crect%20x%3D%2276%22%20y%3D%2210%22%20width%3D%2256%22%20height%3D%22230%22/%3E%3Crect%20x%3D%22103%22%20y%3D%22-16%22%20width%3D%222%22%20height%3D%2226%22/%3E%3Crect%20x%3D%22140%22%20y%3D%22183%22%20width%3D%2250%22%20height%3D%2257%22/%3E%3Crect%20x%3D%22200%22%20y%3D%22185%22%20width%3D%2251%22%20height%3D%2255%22/%3E%3Crect%20x%3D%22254%22%20y%3D%2251%22%20width%3D%2238%22%20height%3D%22189%22/%3E%3Crect%20x%3D%22272%22%20y%3D%2225%22%20width%3D%222%22%20height%3D%2226%22/%3E%3Crect%20x%3D%22300%22%20y%3D%2210%22%20width%3D%2227%22%20height%3D%22230%22/%3E%3Crect%20x%3D%22312%22%20y%3D%22-16%22%20width%3D%222%22%20height%3D%2226%22/%3E%3Crect%20x%3D%22331%22%20y%3D%2293%22%20width%3D%2242%22%20height%3D%22147%22/%3E%3Crect%20x%3D%22376%22%20y%3D%22122%22%20width%3D%2260%22%20height%3D%22118%22/%3E%3Crect%20x%3D%22440%22%20y%3D%2252%22%20width%3D%2230%22%20height%3D%22188%22/%3E%3Crect%20x%3D%22454%22%20y%3D%2226%22%20width%3D%222%22%20height%3D%2226%22/%3E%3Crect%20x%3D%22475%22%20y%3D%22176%22%20width%3D%2247%22%20height%3D%2264%22/%3E%3Crect%20x%3D%22525%22%20y%3D%22185%22%20width%3D%2260%22%20height%3D%2255%22/%3E%3Crect%20x%3D%22594%22%20y%3D%2264%22%20width%3D%2267%22%20height%3D%22176%22/%3E%3Crect%20x%3D%22626%22%20y%3D%2238%22%20width%3D%222%22%20height%3D%2226%22/%3E%3Crect%20x%3D%22668%22%20y%3D%2251%22%20width%3D%2253%22%20height%3D%22189%22/%3E%3Crect%20x%3D%22693%22%20y%3D%2225%22%20width%3D%222%22%20height%3D%2226%22/%3E%3Crect%20x%3D%22728%22%20y%3D%22137%22%20width%3D%2243%22%20height%3D%22103%22/%3E%3Crect%20x%3D%22776%22%20y%3D%2253%22%20width%3D%2229%22%20height%3D%22187%22/%3E%3Crect%20x%3D%22789%22%20y%3D%2227%22%20width%3D%222%22%20height%3D%2226%22/%3E%3Crect%20x%3D%22814%22%20y%3D%2286%22%20width%3D%2245%22%20height%3D%22154%22/%3E%3Crect%20x%3D%22835%22%20y%3D%2260%22%20width%3D%222%22%20height%3D%2226%22/%3E%3Crect%20x%3D%22862%22%20y%3D%2269%22%20width%3D%2231%22%20height%3D%22171%22/%3E%3Crect%20x%3D%22876%22%20y%3D%2243%22%20width%3D%222%22%20height%3D%2226%22/%3E%3Crect%20x%3D%22900%22%20y%3D%2275%22%20width%3D%2233%22%20height%3D%22165%22/%3E%3Crect%20x%3D%22915%22%20y%3D%2249%22%20width%3D%222%22%20height%3D%2226%22/%3E%3Crect%20x%3D%22936%22%20y%3D%2254%22%20width%3D%2259%22%20height%3D%22186%22/%3E%3Crect%20x%3D%22964%22%20y%3D%2228%22%20width%3D%222%22%20height%3D%2226%22/%3E%3Crect%20x%3D%221002%22%20y%3D%22111%22%20width%3D%2245%22%20height%3D%22129%22/%3E%3Crect%20x%3D%221056%22%20y%3D%22177%22%20width%3D%2228%22%20height%3D%2263%22/%3E%3Crect%20x%3D%221093%22%20y%3D%22184%22%20width%3D%2268%22%20height%3D%2256%22/%3E%3Crect%20x%3D%221167%22%20y%3D%2253%22%20width%3D%2265%22%20height%3D%22187%22/%3E%3Crect%20x%3D%221198%22%20y%3D%2227%22%20width%3D%222%22%20height%3D%2226%22/%3E%3Crect%20x%3D%221241%22%20y%3D%22102%22%20width%3D%2242%22%20height%3D%22138%22/%3E%3Crect%20x%3D%221290%22%20y%3D%2282%22%20width%3D%2225%22%20height%3D%22158%22/%3E%3Crect%20x%3D%221301%22%20y%3D%2256%22%20width%3D%222%22%20height%3D%2226%22/%3E%3Crect%20x%3D%221318%22%20y%3D%22185%22%20width%3D%2255%22%20height%3D%2255%22/%3E%3Crect%20x%3D%221379%22%20y%3D%22137%22%20width%3D%2232%22%20height%3D%22103%22/%3E%3Crect%20x%3D%221420%22%20y%3D%22158%22%20width%3D%2229%22%20height%3D%2282%22/%3E%3Crect%20x%3D%221459%22%20y%3D%22165%22%20width%3D%2241%22%20height%3D%2275%22/%3E%3Crect%20x%3D%221510%22%20y%3D%2294%22%20width%3D%2241%22%20height%3D%22146%22/%3E%3Crect%20x%3D%221559%22%20y%3D%22162%22%20width%3D%2238%22%20height%3D%2278%22/%3E%3C/svg%3E") repeat-x bottom center / auto 240px fixed,radial-gradient(640px 440px at 6% 4%,rgba(79,140,255,.26),transparent 66%),radial-gradient(600px 440px at 98% 8%,rgba(255,190,80,.30),transparent 66%),radial-gradient(660px 480px at 92% 62%,rgba(32,201,170,.20),transparent 66%),radial-gradient(620px 480px at 4% 78%,rgba(150,110,255,.20),transparent 66%),linear-gradient(180deg,#f8faff 0%,#edf2fc 100%)}}
.block-container {padding-top: .8rem; max-width: 1480px;}
h1, h2, h3, h4, h5 {color: #0f1b33 !important; letter-spacing: -0.3px;}
h2 {font-family: 'Playfair Display', serif !important; font-weight: 700 !important;}
p, label, li, span {color: #33415c;}
html {scroll-behavior: smooth; font-size: 21px;}
/* ---------- top bar ---------- */
.nav {display:flex;align-items:center;gap:36px;padding:2px 4px}
.stApp .lg, .stApp .lg *, .stApp .nl a {text-decoration:none !important}
.lg {display:flex;align-items:center;gap:12px}
.lt .logo {line-height:1.15}
.lm {width:44px;height:44px;border-radius:13px;background:linear-gradient(135deg,#0f2a5c,#2f7fd0);display:flex;align-items:center;justify-content:center;box-shadow:0 6px 16px rgba(30,80,160,.35)}
.lt small {display:block;line-height:1.2;white-space:nowrap;font-family:'Inter',sans-serif;font-size:.62rem;letter-spacing:.2em;text-transform:uppercase;color:#7a889f;font-weight:600;margin-top:1px}
.st-key-topbar {position:relative;min-height:76px}
.st-key-topbar {display:block !important}
.st-key-topbar [data-testid="stElementContainer"]:has([data-testid="stSelectbox"]) {position:absolute !important;right:18px;top:50%;transform:translateY(-50%);width:190px !important;z-index:3;margin:0 !important}
.st-key-topbar [data-testid="stSelectbox"] {width:190px}
.st-key-topbar .nav {padding-right:215px}
.nl {display:flex;gap:4px;margin-left:auto;align-items:center;white-space:nowrap}
.nl a {color:#33435f;font-weight:600;font-size:.92rem;padding:10px 18px;border-radius:999px;transition:.2s;white-space:nowrap;position:relative;cursor:pointer}
.nl a.hl {background:linear-gradient(135deg,#f6dc8c,#d4a62f);color:#3a2a00;box-shadow:0 6px 16px rgba(212,166,47,.35)}
.nl a.hl:hover {background:linear-gradient(135deg,#f9e6a8,#dcae38);color:#3a2a00}
@media (max-width:1500px){.nav{gap:18px}.nl a{padding:9px 13px !important;font-size:.86rem !important}.logo{font-size:1.3rem}.lm{width:40px;height:40px}.lt small{font-size:.56rem;letter-spacing:.14em}}
@media (max-width:1320px){.lt small{display:none}.nl a{padding:8px 10px !important;font-size:.8rem !important}.nl a.hl span{display:none}}
@media (max-width:1180px){.nl{display:none !important}}
@media (max-width:640px){.lt{display:none}.st-key-topbar .nav{padding-right:200px}}

.nl a:hover {background:#eef3fb;color:#0f2a5c}
.st-key-topbar {background:rgba(255,255,255,.92);backdrop-filter:blur(10px);border:1px solid #e1e8f3;border-radius:20px;padding:12px 18px 14px;box-shadow:0 10px 32px rgba(30,60,120,.10);margin-bottom:14px}
.st-key-topbar [data-baseweb="select"] > div {border-radius:999px !important;background:#f3f6fc !important;border:1px solid #d6e0f0 !important;min-height:42px;font-weight:600;color:#0f2a5c}
.st-key-topbar [data-baseweb="select"] > div:hover {border-color:#d4a62f !important;background:#fff !important}
[data-testid="stHeaderActionElements"], .stApp h2 a, .stApp h3 a {display:none !important}
.stApp h2 {font-size:2.2rem !important;letter-spacing:-.6px;margin-bottom:6px}
.stApp h2:after {content:"";display:block;width:54px;height:4px;border-radius:4px;background:linear-gradient(90deg,#d4a62f,#f2d27a);margin-top:10px}

.xl {font-size:.74rem;letter-spacing:.14em;text-transform:uppercase;color:#6a7b96;font-weight:700;margin:14px 0 2px}
[data-testid="stExpander"] details {border-radius:18px !important;border:1px solid #dfe7f3 !important;background:#fff !important;overflow:hidden;box-shadow:0 8px 24px rgba(30,60,120,.07)}
[data-testid="stExpander"] summary {background:linear-gradient(90deg,#fff6dc,#ffffff 70%) !important;padding:14px 18px !important;font-weight:700 !important;color:#0f2a5c !important;font-size:1.02rem !important}
[data-testid="stExpander"] summary:hover {background:linear-gradient(90deg,#ffefc0,#ffffff 70%) !important}
[data-testid="stExpander"] summary svg {color:#b07d0a !important}
[data-testid="stExpander"] [data-testid="stExpanderDetails"] {padding:6px 22px 20px !important}
[data-testid="stBaseButton-pills"], [data-testid="stBaseButton-pillsActive"] {border-radius:999px !important;font-weight:600 !important;padding:6px 16px !important;transition:.15s}
[data-testid="stBaseButton-pills"] {background:#fff !important;border:1px solid #d6e0f0 !important;color:#33435f !important}
[data-testid="stBaseButton-pills"]:hover {border-color:#d4a62f !important;background:#fffaf0 !important}
[data-testid="stBaseButton-pillsActive"] {background:linear-gradient(135deg,#fff3c9,#f6dc8c) !important;border:1.5px solid #d4a62f !important;color:#5a3d00 !important;box-shadow:0 4px 12px rgba(212,166,47,.3)}
[data-testid="stBaseButton-segmented_controlActive"] {background:linear-gradient(135deg,#fff3c9,#f6dc8c) !important;color:#5a3d00 !important;border-color:#d4a62f !important}
[data-testid="stToggle"] label {font-weight:600;color:#0f2a5c}
.kpi {transition:transform .25s,box-shadow .25s}
.kpi:hover {transform:translateY(-4px);box-shadow:0 18px 40px rgba(30,60,120,.16)}

.logo {font-family:'Playfair Display',serif;font-weight:800;font-size:1.5rem;color:#0f1b33;letter-spacing:-.5px}
.logo span {color:#e6b94a}
.navr {color:#5b6b85;font-size:.9rem}
.navr b {color:#b07d0a}

/* ---------- hero ---------- */
.hero .eyebrow {color:#f6dc8c !important}
.stApp .hero .hc h1, .stApp .hero .hc h1 * {color:#fff !important}
.stApp .hero .hc h1 em {color:transparent !important}
.hero .hs span, .hero .hs .n {color:#fff !important}
.hero .hc p {color:#e8f0fb !important}
.hero {position:relative;min-height:520px;padding:46px 60px 34px;display:flex;flex-direction:column;justify-content:space-between;gap:28px;border-radius:30px;overflow:hidden;background:linear-gradient(135deg,#1c4f8f,#3b8fd4 55%,#f2b968);
       box-shadow:0 26px 60px rgba(20,40,90,.28)}
.slide {position:absolute;inset:0;background-size:cover;background-position:center;opacity:0;animation:fade 28s infinite, kb 28s infinite}
.slide:nth-child(2){animation-delay:7s} .slide:nth-child(3){animation-delay:14s} .slide:nth-child(4){animation-delay:21s}
@keyframes fade {0%{opacity:0} 5%{opacity:1} 25%{opacity:1} 32%{opacity:0} 100%{opacity:0}}
@keyframes kb {0%{transform:scale(1.03) translate(0,0)} 32%{transform:scale(1.14) translate(-1.5%,-1%)} 100%{transform:scale(1.14)}}
.shade {position:absolute;inset:0;background:linear-gradient(90deg,rgba(8,24,60,.80) 0%,rgba(8,24,60,.45) 42%,rgba(8,24,60,0) 78%),linear-gradient(0deg,rgba(8,24,60,.6) 0%,rgba(8,24,60,0) 35%)}
.hc {position:relative;z-index:3;max-width:880px;color:#fff}
.eyebrow {display:inline-block;font-size:.78rem;letter-spacing:.24em;text-transform:uppercase;color:#e6b94a;font-weight:700;
          border:1px solid rgba(230,185,74,.5);padding:7px 16px;border-radius:30px;background:rgba(0,0,0,.25);backdrop-filter:blur(6px);animation:up .9s ease both}
.hc h1 {font-family:'Playfair Display',serif;font-size:3.4rem;line-height:1.08;margin:18px 0 12px;color:#fff !important;font-weight:800;animation:up .9s .15s ease both;text-shadow:0 4px 30px rgba(0,0,0,.5)}
.hc h1 em {font-style:normal;background:linear-gradient(90deg,#fff2c4,#e6b94a);-webkit-background-clip:text;background-clip:text;color:transparent}
.hc p {font-size:1.1rem;color:#dbe5f2;line-height:1.5;max-width:640px;animation:up .9s .3s ease both}
.cta {display:inline-block;margin-top:20px;padding:15px 30px;border-radius:14px;font-weight:800;color:#231a05 !important;text-decoration:none !important;
      background:linear-gradient(120deg,#f6dc8c,#d4a62f);box-shadow:0 12px 34px rgba(230,185,74,.45);animation:up .9s .45s ease both;transition:transform .2s}
.cta:hover {transform:translateY(-3px)}
.cta2 {display:inline-block;margin:20px 0 0 14px;padding:14px 26px;border-radius:14px;font-weight:700;color:#fff !important;text-decoration:none !important;
       border:1px solid rgba(255,255,255,.35);backdrop-filter:blur(6px);animation:up .9s .5s ease both}
@keyframes up {from{opacity:0;transform:translateY(26px)} to{opacity:1;transform:none}}
.hstats {position:relative;z-index:3;display:flex;gap:16px;animation:up 1s .7s ease both}
.hs {flex:1;padding:14px 20px !important;background:rgba(255,255,255,.08);border:1px solid rgba(255,255,255,.16);border-radius:18px;padding:16px 20px;backdrop-filter:blur(14px)}
.hs .n {font-size:2rem;font-weight:800;color:#fff;font-variant-numeric:tabular-nums}
.hs .t {font-size:.78rem;letter-spacing:.1em;text-transform:uppercase;color:#aab9ce}
@property --a {syntax:'<integer>';initial-value:0;inherits:false}
@property --b {syntax:'<integer>';initial-value:0;inherits:false}
.cn {animation:cnt 2.4s .9s ease-out forwards;counter-reset:a var(--a)}
.cn::after {content:counter(a)}
.c84 {--to:84} .c80 {animation-name:cnt80} .c10 {animation-name:cnt10}
.c84 {animation-name:cnt84}
@keyframes cnt84 {to{--a:84}} @keyframes cnt80 {to{--a:80}} @keyframes cnt10 {to{--a:10}}
.cr {animation:cntr 2.4s .9s ease-out forwards;counter-reset:b var(--b)}
.cr::after {content:"0." counter(b, decimal-leading-zero)}
@keyframes cntr {to{--b:98}}
.pct::after {content:counter(a) "%"}
.credit {position:absolute;right:22px;top:18px;font-size:.68rem;color:#c9d3e2;opacity:.8;background:rgba(0,0,0,.35);padding:3px 10px;border-radius:20px}

/* ---------- steps ---------- */
.steps {display:grid;grid-template-columns:repeat(3,1fr);gap:14px;margin:16px 0 4px}
.step {display:flex;align-items:center;gap:14px;background:rgba(255,255,255,.85);border:1px solid #dfe7f3;border-radius:16px;padding:12px 18px;box-shadow:0 6px 18px rgba(30,60,120,.07);backdrop-filter:blur(6px);transition:transform .2s}
.step:hover {transform:translateY(-3px)}
.step .ic {display:inline-flex;flex:none;width:36px;height:36px;border-radius:50%;background:linear-gradient(120deg,#f6dc8c,#d4a62f);color:#231a05;font-weight:800;align-items:center;justify-content:center}
.step b {display:block;color:#0f1b33;font-size:.98rem;margin:0}
.step span {color:#5b6b85;font-size:.8rem;line-height:1.35;display:block}
.sec {font-size:.78rem;letter-spacing:.2em;text-transform:uppercase;color:#b07d0a;font-weight:700;margin:14px 0 -10px}
.stButton button[kind="primary"] {background:linear-gradient(120deg,#f6dc8c,#d4a62f);border:none;color:#231a05 !important;border-radius:14px;font-weight:800}
div[data-testid="stVerticalBlockBorderWrapper"] {background:#fff;border:1px solid #e1e8f3 !important;border-radius:22px;box-shadow:0 14px 40px rgba(30,60,120,.10)}
div[data-testid="stExpander"] {border-radius:14px;background:#f5f8fd;border:1px solid #dfe7f2}
[data-testid="stTab"] {font-weight:700;font-size:1rem;padding:10px 14px !important;height:auto !important}
[data-testid="stTab"] p {font-size:1.02rem !important}
[data-testid="stMain"] [data-testid="stTabX"]:nth-child(4) {background:linear-gradient(120deg,#fff3c9,#f6dc8c);border-radius:14px;border:2px solid #d4a62f;box-shadow:0 6px 18px rgba(212,166,47,.4);margin:0 6px}
[data-testid="stMain"] [data-testid="stTabX"]:nth-child(4) p {color:#4a3500 !important;font-weight:800 !important}
[data-testid="stTab"] p {color:#5b6b85 !important}
[data-testid="stTab"][aria-selected="true"] p {color:#0f1b33 !important}
div[data-testid="stPills"] button, div[data-testid="stSegmentedControl"] button {border-radius:30px !important}
.info {background:#fff;border:1px solid #e1e8f3;border-radius:18px;padding:20px 24px;color:#33415c}
.info b {color:#0f1b33}
.kpi {min-height:132px;background:#fff;border:1px solid #e1e8f3;border-radius:20px;padding:22px 24px;box-shadow:0 10px 26px rgba(30,60,120,.09);margin-top:8px;transition:transform .2s}
.kpi:hover {transform:translateY(-4px)}
.kpi .kl {font-size:.72rem;letter-spacing:.12em;text-transform:uppercase;color:#6b7b95}
.kpi .kv {font-size:1.7rem;font-weight:800;color:#0f1b33;margin-top:4px}
.kpi .ks {font-size:.8rem;color:#0f8f93;margin-top:2px}
.gal {display:grid;grid-template-columns:repeat(3,1fr);gap:14px}
.gal div {position:relative;height:300px;border-radius:18px;overflow:hidden;background:linear-gradient(135deg,#3b8fd4,#f2b968)}
.gal img {width:100%;height:100%;object-fit:cover;transition:transform .6s}
.gal div:hover img {transform:scale(1.1)}
.gal span {position:absolute;left:12px;bottom:10px;color:#fff;font-weight:600;text-shadow:0 2px 10px #000}
.footer {color:#6b7b95;font-size:.8rem;margin-top:26px;text-align:center;line-height:1.6}
.mapbanner {background:linear-gradient(120deg,#0f2a5c,#1f5fa8 65%,#3b8fd4);border-radius:22px;padding:26px 32px;margin-bottom:14px;box-shadow:0 14px 36px rgba(20,60,140,.25)}
.mb1 {font-family:'Playfair Display',serif;font-size:2.1rem;font-weight:700;color:#fff}
.mb2 {color:#dbe8fa;font-size:1.08rem;line-height:1.55;margin-top:6px;max-width:980px}
.ctl {font-size:.82rem;letter-spacing:.14em;text-transform:uppercase;color:#b07d0a;font-weight:800;margin:4px 0 4px}
.gal2 {display:grid;grid-template-columns:repeat(3,1fr);gap:16px;margin-bottom:10px}
.gc {position:relative;height:230px;margin-bottom:6px;border-radius:20px;overflow:hidden;background:linear-gradient(135deg,#3b8fd4,#f2b968);box-shadow:0 10px 26px rgba(30,60,120,.15)}
.gi {position:absolute;inset:0;background-size:cover;background-position:center;transition:transform .7s}
.gc:hover .gi {transform:scale(1.1)}
.gt {position:absolute;left:0;right:0;bottom:0;padding:30px 16px 14px;background:linear-gradient(0deg,rgba(8,24,60,.88),rgba(8,24,60,0))}
.gt b {display:block;color:#fff;font-size:1.1rem}
.gt span {color:#f6dc8c;font-size:.9rem;font-weight:600}
.abouthero {background:linear-gradient(120deg,#0f2a5c,#1f5fa8 60%,#3b8fd4);border-radius:24px;padding:36px 40px;margin-bottom:10px;box-shadow:0 18px 44px rgba(20,60,140,.28)}
.ah1 {font-family:'Playfair Display',serif;font-size:2rem;font-weight:700;color:#fff;line-height:1.25}
.ah2 {color:#dbe8fa;font-size:1.05rem;line-height:1.6;margin-top:12px;max-width:900px}
.tl {display:grid;grid-template-columns:repeat(3,1fr);gap:16px;margin:10px 0 18px}
.tli {background:#fff;border:1px solid #e1e8f3;border-radius:20px;padding:22px;box-shadow:0 8px 22px rgba(30,60,120,.08)}
.tli i {display:inline-flex;width:34px;height:34px;border-radius:50%;background:linear-gradient(120deg,#f6dc8c,#d4a62f);color:#231a05;font-weight:800;align-items:center;justify-content:center;font-style:normal}
.tli b {display:block;color:#0f1b33;margin:10px 0 4px;font-size:1.05rem}
.tli span {color:#5b6b85;font-size:.92rem;line-height:1.5}
.chip {display:inline-block;margin:0 6px 8px 0;padding:6px 14px;border-radius:20px;background:#eaf2fc;color:#0f4c8a !important;font-weight:600;font-size:.88rem}
@media (max-width: 800px) {.hc h1{font-size:2.1rem}.hero{padding:28px 22px}.hstats{flex-wrap:wrap}.steps,.gal,.gal2,.tl{grid-template-columns:1fr}}

/* ---------- force a light look (even if the phone is in dark mode) ---------- */
:root{color-scheme:light}
[data-baseweb="select"] > div{background:#fff !important;color:#0f1b33 !important;border:1px solid #d6e0f0 !important;border-radius:14px !important;min-height:46px}
[data-baseweb="select"] div, [data-baseweb="select"] span, [data-baseweb="select"] input{color:#0f1b33 !important}
[data-baseweb="popover"] ul, [data-baseweb="popover"] [role="listbox"]{background:#fff !important}
[data-baseweb="popover"] li{background:#fff !important;color:#0f1b33 !important}
[data-baseweb="popover"] li:hover, [data-baseweb="popover"] li[aria-selected="true"]{background:#fff3c9 !important}
[data-baseweb="input"], [data-baseweb="base-input"], [data-baseweb="input"] input, [data-testid="stNumberInput"] input{background:#fff !important;color:#0f1b33 !important}
button[kind="pills"]{background:#fff !important;border:1px solid #d6e0f0 !important;color:#33435f !important;border-radius:999px !important;font-weight:600 !important}
button[kind="pillsActive"]{background:linear-gradient(135deg,#fff3c9,#f6dc8c) !important;border:1.5px solid #d4a62f !important;color:#5a3d00 !important;border-radius:999px !important;font-weight:700 !important}
button[kind="pills"] *, button[kind="pillsActive"] *{color:inherit !important}
button[kind="segmented_control"]{background:#fff !important;color:#33435f !important}
button[kind="segmented_controlActive"]{background:linear-gradient(135deg,#fff3c9,#f6dc8c) !important;color:#5a3d00 !important}
.st-key-secnav{margin:4px 0 16px}
.st-key-secnav button{padding:9px 18px !important;font-size:.98rem !important}
/* ---------- key numbers + price drivers ---------- */
.kg{display:grid;grid-template-columns:repeat(4,1fr);gap:16px;margin:10px 0 22px}
.kg3{display:grid;grid-template-columns:repeat(3,1fr);gap:14px}
.kg .kpi,.kg3 .kpi{margin-top:0;min-width:0}
.kv.rng{white-space:nowrap}
.drv{background:#fff;border:1px solid #e1e8f3;border-radius:20px;padding:10px 22px 16px;box-shadow:0 10px 26px rgba(30,60,120,.08)}
.dr{margin:14px 0}
.dt{display:flex;justify-content:space-between;gap:12px;font-weight:600;color:#0f1b33;font-size:.95rem}
.dt b{white-space:nowrap}.dt b.up{color:#118a56}.dt b.dn{color:#d6455a}
.db{height:12px;border-radius:8px;background:#e9eef7;margin-top:6px;overflow:hidden}
.db i{display:block;height:100%;border-radius:8px}
.db i.up{background:linear-gradient(90deg,#4fd69a,#1fb56f)}.db i.dn{background:linear-gradient(90deg,#ff9aa5,#ff6b7a)}
@media (max-width:1100px){.kg{grid-template-columns:repeat(2,1fr)}}
/* ---------- phones ---------- */
@media (max-width:800px){
 html{font-size:16px}
 html,body,.stApp,[data-testid="stMain"]{overflow-x:hidden !important;max-width:100vw}
 .block-container{padding:.5rem .8rem 3rem !important}
 *{backdrop-filter:none !important;-webkit-backdrop-filter:none !important}
 .stApp h2{font-size:1.7rem !important}
 .st-key-topbar{padding:9px 12px;min-height:60px;border-radius:16px}
 .st-key-topbar [data-testid="stElementContainer"]:has([data-testid="stSelectbox"]){right:10px;width:165px !important}
 .st-key-topbar [data-testid="stSelectbox"]{width:165px}
 .st-key-topbar .nav{padding-right:175px}
 .hero{height:auto !important;min-height:0;padding:24px 18px 20px;border-radius:22px;gap:18px}
 .hc h1{font-size:2rem;margin:14px 0 8px}
 .hc p{font-size:1rem}
 .eyebrow{font-size:.66rem;letter-spacing:.16em;padding:6px 12px}
 .cta,.cta2{display:block;text-align:center;margin:12px 0 0;padding:14px 18px}
 .slide{animation:none !important}.slide:not(:first-child){display:none}.slide:first-child{opacity:1;transform:none}
 .credit{display:none}
 .hstats{display:grid;grid-template-columns:1fr 1fr;gap:10px}
 .hs{padding:12px 14px !important}.hs .n{font-size:1.5rem}.hs .t{font-size:.66rem;letter-spacing:.06em}
 .step{padding:12px 14px}
 .kg,.kg3{grid-template-columns:1fr 1fr;gap:10px}
 .kpi{min-height:0;padding:14px;border-radius:16px}.kpi .kv{font-size:1.25rem}.kpi .kl{font-size:.64rem}.kpi .ks{font-size:.74rem}
 .kv.rng{white-space:normal;font-size:1rem !important;line-height:1.35 !important}
 .drv{padding:6px 14px 12px}.dt{font-size:.88rem}
 .mapbanner,.abouthero{padding:18px 16px;border-radius:18px}.mb1{font-size:1.45rem}.mb2{font-size:.95rem}.ah1{font-size:1.35rem}.ah2{font-size:.98rem}
 .gc{height:200px}.gal2{grid-template-columns:1fr}
 .info{padding:16px}
 .st-key-secnav button{padding:8px 13px !important;font-size:.88rem !important}
 [data-testid="stExpander"] [data-testid="stExpanderDetails"]{padding:4px 12px 14px !important}
}
@media (max-width:420px){.kg3{grid-template-columns:1fr}}
/* ---------- round 3: richer, more formal look ---------- */
[data-variant="pills"]{background:#fff !important;border:1px solid #d6e0f0 !important;color:#33435f !important;border-radius:999px !important;font-weight:600 !important}
[data-variant="pills"][aria-checked="true"], [data-variant="pills"][data-selected="true"]{background:linear-gradient(135deg,#fff3c9,#f6dc8c) !important;border:1.5px solid #d4a62f !important;color:#5a3d00 !important;font-weight:700 !important}
[data-variant="pills"] *{color:inherit !important}
.st-key-secnav [role="radiogroup"] > button:nth-child(4){background:linear-gradient(135deg,#2563eb,#20c9aa) !important;border:none !important;color:#fff !important;font-weight:800 !important;box-shadow:0 8px 22px rgba(37,99,235,.42);animation:glow 2.4s ease-in-out infinite}
.st-key-secnav [role="radiogroup"] > button:nth-child(4)[aria-checked="true"]{background:linear-gradient(135deg,#1d4ed8,#0f9fa0) !important;outline:3px solid rgba(246,220,140,.95)}
@keyframes glow{0%,100%{box-shadow:0 8px 22px rgba(37,99,235,.38)}50%{box-shadow:0 10px 30px rgba(32,201,170,.62)}}
.hs{background:rgba(8,20,48,.74) !important;border:1px solid rgba(255,255,255,.24) !important}
.hs .n{color:#fff !important;text-shadow:0 2px 8px rgba(0,0,0,.5)}.hs .t{color:#dbe6f6 !important}
.shade{background:linear-gradient(90deg,rgba(8,24,60,.80) 0%,rgba(8,24,60,.5) 45%,rgba(8,24,60,.12) 85%),linear-gradient(0deg,rgba(8,24,60,.88) 0%,rgba(8,24,60,.3) 38%,rgba(8,24,60,0) 60%) !important}
.kpi{background:linear-gradient(180deg,#fff,#f7faff) !important;--ac:#3b82f6;box-shadow:inset 0 4px 0 var(--ac),0 10px 26px rgba(30,60,120,.09) !important}
.kg .kpi:nth-child(2),.kg3 .kpi:nth-child(2){--ac:#20c9aa}.kg .kpi:nth-child(3),.kg3 .kpi:nth-child(3){--ac:#8b5cf6}.kg .kpi:nth-child(4){--ac:#f5b942}
div[data-testid="stVerticalBlockBorderWrapper"]{border:2px solid transparent !important;background:linear-gradient(#ffffff,#ffffff) padding-box,linear-gradient(130deg,#9ec5ff,#8ee3d3,#ffd98a) border-box !important}
.drv,.info{border:2px solid transparent !important;background:linear-gradient(#fff,#fff) padding-box,linear-gradient(130deg,#bcd6ff,#a8ecdf,#ffe3a6) border-box !important}
.stApp h5{border-left:4px solid #d4a62f;padding-left:10px;margin-top:6px}
.sec{display:inline-flex;align-items:center;gap:8px}
.sec::before{content:"";width:9px;height:9px;border-radius:50%;background:linear-gradient(135deg,#2563eb,#20c9aa)}
.stApp h2{background:linear-gradient(90deg,#0f1b33,#1d4ed8 70%);-webkit-background-clip:text;background-clip:text;-webkit-text-fill-color:transparent;color:transparent !important}
.st-key-secnav button{font-size:1rem !important}
@media (max-width:800px){
 .shade{background:linear-gradient(180deg,rgba(8,24,60,.55) 0%,rgba(8,24,60,.72) 50%,rgba(8,24,60,.93) 100%) !important}
 .hs{padding:12px 14px !important}
}
</style>
""",
    unsafe_allow_html=True,
)


@st.cache_resource
def load_files():
    model = joblib.load(MODELS / "linear_model.joblib")
    model_columns = joblib.load(MODELS / "model_columns.joblib")
    input_columns = joblib.load(MODELS / "input_columns.joblib")
    profile = joblib.load(MODELS / "community_profile.joblib")
    options = joblib.load(MODELS / "options.joblib")
    return model, model_columns, input_columns, profile, options


model, model_columns, input_columns, profile, options = load_files()


@st.cache_resource
def community_matcher():
    # Machine learning for search: every community name becomes a TF-IDF vector of 2-4 letter pieces,
    # so a typed word with mistakes still lands close to the right name (cosine similarity).
    from sklearn.feature_extraction.text import TfidfVectorizer
    names = list(options["communities"])
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), lowercase=True)
    return vec, vec.fit_transform(names), names


def fuzzy_communities(q, k=4):
    import difflib
    vec, X, names = community_matcher()
    q = q.strip().lower()
    sims = (X @ vec.transform([q]).T).toarray().ravel()
    scored = []
    for i, n in enumerate(names):
        nl = n.lower()
        score = 0.6 * float(sims[i]) + 0.4 * difflib.SequenceMatcher(None, q, nl).ratio() + (0.25 if q in nl else 0.0)
        scored.append((score, n))
    scored.sort(reverse=True)
    return [n for sc, n in scored[:k] if sc > 0.3]


def _use_pick():
    v = st.session_state.get("cq_pick")
    if v:
        st.session_state["community"] = v
        st.session_state["cq"] = ""
        st.session_state["cq_pick"] = None


def make_details(community, property_type, area, year_built, floor, total_floors, view, furnishing, condition, parking, chiller):
    row = profile.loc[community]
    year = options["listing_year"]
    category = options["type_map"][property_type]["property_category"]
    return {
        "community": community,
        "zone": row["zone"],
        "is_freehold": bool(row["is_freehold"]),
        "lat": float(row["lat"]),
        "lon": float(row["lon"]),
        "property_category": category,
        "property_type": property_type,
        "bedrooms": options["type_map"][property_type]["bedrooms"],
        "area_sqft": area,
        "floor": floor,
        "total_floors": total_floors,
        "year_built": year_built,
        "view": view,
        "furnishing": furnishing,
        "condition": condition,
        "parking_spaces": parking,
        "chiller_included": chiller,
        "metro_station": row["metro_station"],
        "metro_line": row["metro_line"],
        "metro_distance_min": float(row["metro_distance_min"]),
        "metro_distance_type": row["metro_distance_type"],
        "to_burj_khalifa_km": float(row["to_burj_khalifa_km"]),
        "mortgage_rate_at_listing": options["mortgage_rate"],
        "listed_before_built": year_built > year,
        "listing_year": year,
        "listing_month": options["listing_month"],
        "property_age": year - year_built,
        "months_since_2020": options["months_since_2020"],
        "floor_ratio": (floor / total_floors) if total_floors > 0 else 0.0,
        "is_walk_to_metro": int(row["metro_distance_type"] == "walk"),
    }


def predict_prices(list_of_details):
    new = pd.DataFrame(list_of_details)[input_columns]
    new = pd.get_dummies(new)
    new = new.reindex(columns=model_columns, fill_value=0).astype(float)
    return np.exp(model.predict(new))


def _default_map_type():
    apt = [k for k, v in options["type_map"].items() if v["property_category"] == "apartment"]
    two = [k for k in apt if options["type_map"][k]["bedrooms"] == 2]
    return (two or apt or list(options["type_map"].keys()))[0]


@st.cache_resource
def price_map_data(ptype=None):
    ptype = ptype or _default_map_type()
    cat = options["type_map"][ptype]["property_category"]
    fl, tf = (5, 20) if cat == "apartment" else (0, 0)
    size = 1000 if cat == "apartment" else 2500
    rows = [
        make_details(c, ptype, size, 2018, fl, tf, options["view"][0], options["furnishing"][0], options["condition"][0], 1, False)
        for c in options["communities"]
    ]
    prices = predict_prices(rows)
    df = pd.DataFrame(
        {
            "community": options["communities"],
            "lat": [float(profile.loc[c, "lat"]) for c in options["communities"]],
            "lon": [float(profile.loc[c, "lon"]) for c in options["communities"]],
            "price": prices,
            "size": size,
        }
    )
    return df, ptype


def style(chart, h=340):
    return (
        chart.properties(height=h)
        .configure(background="transparent")
        .configure_view(strokeWidth=0)
        .configure_axis(labelFontSize=14, titleFontSize=15, gridColor="#0f1b3314", labelColor="#44536e", titleColor="#44536e", domainColor="#0f1b3333", tickColor="#0f1b3333")
        .configure_legend(labelColor="#33415c", titleColor="#33415c")
    )


def usd(x):
    return f"${x:,.0f}"


def pretty_type(k):
    t = k.replace("_", " ")
    return t[0].upper() + t[1:] if t else t


def pick(widget, label, opts, default, **kw):
    """pills / segmented control that always returns a value (even if the user un-clicks)."""
    val = widget(label, opts, default=default, selection_mode="single", **kw)
    return default if val is None else val


def result_card(price, low, high, caption, photo, tag):
    html = f"""
<!doctype html><html><head><meta charset="utf-8">
<style>
body{{margin:0;font-family:'Segoe UI',system-ui,sans-serif;background:transparent}}
.card{{background:#fff;border:1px solid #e1e8f3;border-radius:24px;overflow:hidden;box-shadow:0 24px 60px rgba(30,60,120,.18);animation:rise .7s ease both}}
@keyframes rise{{from{{opacity:0;transform:translateY(18px)}}to{{opacity:1;transform:none}}}}
.ph{{position:relative;height:clamp(170px,48vw,250px);background:linear-gradient(135deg,#3b8fd4,#f2b968) center/cover no-repeat}}
.ph img{{width:100%;height:100%;object-fit:cover;display:block;animation:zoom 14s ease-in-out infinite alternate}}
@keyframes zoom{{from{{transform:scale(1)}}to{{transform:scale(1.12)}}}}
.ph:after{{content:"";position:absolute;inset:0;background:linear-gradient(0deg,rgba(8,24,60,.55) 0%,rgba(8,24,60,0) 55%)}}
.tag{{position:absolute;left:14px;right:14px;bottom:12px;z-index:2;color:#fff;font-weight:600;font-size:clamp(.74rem,3.2vw,.92rem);background:rgba(8,24,60,.62);padding:7px 14px;border-radius:20px;border:1px solid rgba(255,255,255,.2);width:fit-content;max-width:calc(100% - 28px)}}
.ill{{position:absolute;right:14px;top:12px;z-index:2;font-size:.66rem;color:#dbe5f2;background:rgba(0,0,0,.4);padding:3px 10px;border-radius:20px}}
.body{{padding:22px clamp(16px,5vw,32px) 28px}}
.lab{{font-size:.76rem;letter-spacing:.18em;color:#b07d0a;text-transform:uppercase;font-weight:700}}
.price{{font-size:clamp(2.1rem,11.5vw,4.2rem);font-weight:800;line-height:1.1;margin:6px 0 2px;color:#0f1b33;white-space:nowrap}}
.aed{{font-size:clamp(1.05rem,5.2vw,1.35rem);color:#0f8f93;font-weight:600}}
.cap{{color:#6b7b95;font-size:.85rem;margin-top:4px}}
.bar{{position:relative;height:12px;border-radius:8px;background:#e7edf6;margin-top:26px}}
.fill{{position:absolute;left:0;top:0;height:100%;width:0;border-radius:8px;background:linear-gradient(90deg,#9ad8da,#0f9fa0,#d4a62f,#0f9fa0,#9ad8da);transition:width 1.4s cubic-bezier(.2,.8,.2,1)}}
.dot{{position:absolute;left:0;top:-6px;width:24px;height:24px;margin-left:-12px;background:#d4a62f;border:3px solid #fff;border-radius:50%;box-shadow:0 2px 12px rgba(212,166,47,.7);transition:left 1.4s cubic-bezier(.2,.8,.2,1)}}
.rl{{display:flex;justify-content:space-between;margin-top:12px;color:#6b7b95;font-size:.92rem}}
.rl b{{display:block;color:#0f1b33;font-size:1.05rem}}
.stats{{display:flex;gap:clamp(6px,2vw,12px);margin-top:20px}}
.st{{flex:1;min-width:0;background:#f4f7fc;border:1px solid #e1e8f3;border-radius:14px;padding:12px 8px;text-align:center}}
.st .n{{font-size:clamp(1.15rem,5.4vw,1.6rem);font-weight:800;color:#b07d0a}}
.st .t{{font-size:clamp(.64rem,2.7vw,.82rem);color:#6b7b95}}
</style></head><body>
<div class="card">
 <div class="ph"><img src="{photo}" alt="" onerror="this.style.display='none'"><div class="tag">{tag}</div><div class="ill">{T("Illustrative photo")}</div></div>
 <div class="body">
 <div class="lab">{T("Estimated price")}</div>
 <div class="price" id="p">$0</div>
 <div class="aed" id="a">About AED 0</div>
 <div class="cap">{caption}</div>
 <div class="bar"><div class="fill" id="f"></div><div class="dot" id="d"></div></div>
 <div class="rl"><span>{T("Low")}<b id="lo">$0</b></span><span style="text-align:right">{T("High")}<b id="hi">$0</b></span></div>
 <div class="stats">
  <div class="st"><div class="n"><span id="s1">0</span>%</div><div class="t">{T("estimates within 20%")}</div></div>
  <div class="st"><div class="n"><span id="s2">0</span>%</div><div class="t">{T("typical error")}</div></div>
  <div class="st"><div class="n" id="s3">0</div><div class="t">{T("R² score")}</div></div>
 </div>
 </div>
</div>
<script>
var P={price:.2f},L={low:.2f},H={high:.2f};
function fmt(x){{return Math.round(x).toLocaleString('en-US');}}
function count(id,to,dur,f){{var t0=performance.now();(function s(n){{var k=Math.min(1,(n-t0)/dur);k=1-Math.pow(1-k,3);document.getElementById(id).textContent=f(to*k);if(k<1)requestAnimationFrame(s);}})(t0);}}
count('p',P,1300,function(v){{return '$'+fmt(v);}});
count('a',P*3.6725,1300,function(v){{return 'About AED '+fmt(v);}});
count('lo',L,1300,function(v){{return '$'+fmt(v);}});
count('hi',H,1300,function(v){{return '$'+fmt(v);}});
count('s1',80,1200,function(v){{return Math.round(v);}});
count('s2',10.2,1200,function(v){{return v.toFixed(1);}});
count('s3',0.98,1200,function(v){{return v.toFixed(2);}});
setTimeout(function(){{document.getElementById('f').style.width='100%';document.getElementById('d').style.left='50%';}},120);
</script></body></html>"""
    components.html(html, height=700)


# ============================================================================= PAGE
_LOGO = ('<svg width="26" height="26" viewBox="0 0 26 26"><rect x="2" y="12" width="5" height="12" rx="1" fill="#fff" opacity=".75"/>'
         '<rect x="9" y="4" width="6" height="20" rx="1" fill="#f2d27a"/><rect x="17" y="9" width="5" height="15" rx="1" fill="#fff" opacity=".9"/></svg>')
with st.container(key="topbar"):
    st.selectbox("Language", list(LANGS.keys()), format_func=lambda k: "🌐  " + LANGS[k], key="lang", label_visibility="collapsed")
    _cur = st.session_state.get("lang", "en")
    st.markdown(
        f'<div class="nav"><a class="lg" href="#"><div class="lm">{_LOGO}</div>'
        f'<div class="lt"><div class="logo">FairPrice<span>.</span>Property</div><small>{T("Dubai property price estimator")}</small></div></a>'
        f'<div class="nl"><a data-go="valuation">{T("Property valuation")}</a><a data-go="insights">{T("Price analysis")}</a><a data-go="map" class="hl"><span>🗺️ </span>{T("Explore the map")}</a></div></div>',
        unsafe_allow_html=True,
    )
if _cur in RTL:
    st.markdown("<style>[data-testid='stMain'] .block-container{direction:rtl;text-align:right}[data-testid='stMain'] .block-container .hero,[data-testid='stMain'] .block-container .steps{direction:rtl}[data-testid='stMain'] [data-testid='stSlider'],[data-testid='stMain'] [data-testid='stSelectbox'] div{direction:ltr}</style>", unsafe_allow_html=True)

slides = "".join(f'<div class="slide" style="background-image:url(\'{u}\')"></div>' for u in [SKY["night"], SKY["marina_sunset"], SKY["sunset"], SKY["palm"]])
st.markdown(
    f"""
<div class="hero">
  {slides}
  <div class="shade"></div>
  <div class="credit">Illustrative photos · Unsplash</div>
  <div class="hc">
    <span class="eyebrow">{T("AI property valuation · Dubai")}</span>
    <h1>{T("Know the true value of a")} <em>{T("Dubai property")}</em></h1>
    <p>{T("Choose a community, a property type and a size, and see a fair market price in seconds. Then explore Dubai on an interactive 3D map with real buildings.")}</p>
    <a class="cta" data-go="valuation">{T("Get my estimate")}</a><a class="cta2" data-go="map">{T("Explore the map")}</a>
  </div>
  <div class="hstats">
    <div class="hs"><div class="n"><span class="cn c84"></span></div><div class="t">{T("Dubai communities")}</div></div>
    <div class="hs"><div class="n"><span class="cn c80 pct"></span></div><div class="t">{T("estimates within 20%")}</div></div>
    <div class="hs"><div class="n"><span class="cn c10 pct"></span></div><div class="t">{T("typical error")}</div></div>
    <div class="hs"><div class="n"><span class="cr"></span></div><div class="t">{T("R² score")}</div></div>
  </div>
</div>
<div class="steps">
  <div class="step"><div class="ic">1</div><div><b>{T("Enter property details")}</b><span>{T("Choose the community, property type (apartment or villa) and size in sqft. Extras like view are optional.")}</span></div></div>
  <div class="step"><div class="ic">2</div><div><b>{T("Get an instant price")}</b><span>{T("The estimate updates automatically as you change details. No button is needed.")}</span></div></div>
  <div class="step"><div class="ic">3</div><div><b>{T("Review the analysis")}</b><span>{T("See what raises or lowers the price, compare areas, plan a mortgage and explore the map.")}</span></div></div>
</div>
""",
    unsafe_allow_html=True,
)

# ----------------------------------------------------------------------------- estimator
st.markdown(f'<div id="valuation"></div><div class="sec">{T("Your property")}</div>', unsafe_allow_html=True)
st.header(T("Property valuation"))

types = options["type_map"]
cats = []
for k, v in types.items():
    if v["property_category"] not in cats:
        cats.append(v["property_category"])

left, right = st.columns([1.05, 1], gap="large")

with left:
    with st.container(border=True):
        st.markdown("##### " + T("Step 1 · Location"))
        st.text_input("Search", key="cq", placeholder="Search a community, e.g. dubay marnia", label_visibility="collapsed")
        _q = st.session_state.get("cq", "").strip()
        if _q:
            _m = fuzzy_communities(_q)
            if _m:
                st.caption("Closest matches. Tap one:")
                st.pills("Matches", _m, selection_mode="single", key="cq_pick", on_change=_use_pick, label_visibility="collapsed")
            else:
                st.caption("No community found. Try another spelling.")
        community = st.selectbox("Community", options["communities"], key="community", label_visibility="collapsed")

        st.markdown("##### " + T("Step 2 · Property type"))
        cat_default = "apartment" if "apartment" in cats else cats[0]
        category = pick(st.segmented_control, "Category", cats, cat_default, format_func=lambda x: {"apartment": "🏢 " + T("Apartment"), "villa": "🏡 " + T("Villa")}.get(x, "🏘️ " + pretty_type(x)), label_visibility="collapsed")
        in_cat = [k for k, v in types.items() if v["property_category"] == category]
        d1 = next((k for k in in_cat if types[k]["bedrooms"] == 1), in_cat[0])
        property_type = pick(st.pills, "Type", in_cat, d1, format_func=pretty_type, label_visibility="collapsed") if len(in_cat) > 1 else in_cat[0]

        st.markdown("##### " + T("Step 3 · Size and age"))
        a_min, a_max = int(options["area_min"]), int(min(options["area_max"], 15000))
        area = st.slider(T("Area (sqft)"), a_min, a_max, int(min(max(1000, a_min), a_max)), step=10, format="%d sqft")
        y_min, y_max = int(options["year_built_min"]), int(options["year_built_max"])
        year_user = st.slider(T("Year built"), y_min, 2026, int(min(max(2018, y_min), y_max)))
        year_built = min(int(year_user), y_max)  # the model only knows buildings up to y_max
        if year_user > y_max:
            st.info(T("Newer than the data the model learned from") + f" ({y_min}–{y_max}). " + T("The price is calculated as if built in") + f" {y_max}.", icon="ℹ️")

        floor, total_floors = 0, 0
        if category == "apartment":
            f1, f2 = st.columns(2)
            total_floors = f1.slider(T("Floors in the building"), 1, 80, 20)
            floor = f2.slider(T("Your floor"), 0, int(total_floors), int(min(5, total_floors)))

        with st.expander(T("Step 4 · Additional details (optional)"), expanded=False):
            st.markdown('<div class="xl">🌇 ' + T("View") + '</div>', unsafe_allow_html=True)
            view = pick(st.pills, "View", options["view"], options["view"][0], format_func=pretty_type, label_visibility="collapsed")
            st.markdown('<div class="xl">🛋️ ' + T("Furnishing") + '</div>', unsafe_allow_html=True)
            furnishing = pick(st.pills, "Furnishing", options["furnishing"], options["furnishing"][0], format_func=pretty_type, label_visibility="collapsed")
            st.markdown('<div class="xl">🔧 ' + T("Condition") + '</div>', unsafe_allow_html=True)
            condition = pick(st.pills, "Condition", options["condition"], options["condition"][0], format_func=pretty_type, label_visibility="collapsed")
            st.markdown('<div class="xl">🚗 ' + T("Parking spaces") + '</div>', unsafe_allow_html=True)
            parking = pick(st.pills, "Parking spaces", [0, 1, 2, 3, 4], 1, label_visibility="collapsed")
            chiller = st.toggle("❄️  " + T("Chiller included"), value=False)

pretty = pretty_type(property_type)
valid = True
base = dict(
    community=community, property_type=property_type, area=float(area), year_built=int(year_built), floor=int(floor),
    total_floors=int(total_floors), view=view, furnishing=furnishing, condition=condition, parking=int(parking), chiller=bool(chiller),
)


def mk(**over):
    d = {**base, **over}
    cat = options["type_map"][d["property_type"]]["property_category"]
    if cat != "apartment":
        d["floor"], d["total_floors"] = 0, 0
    elif d["total_floors"] == 0:
        d["floor"], d["total_floors"] = 5, 20
    return make_details(**d)


price = float(predict_prices([mk()])[0])

with right:
    if category == "apartment":
        photo = INTERIORS[sum(ord(c) for c in community) % len(INTERIORS)]
        if int(total_floors) >= 25:
            photo = MARINA_TOWERS[sum(ord(c) for c in community) % len(MARINA_TOWERS)]
        tag = f"{community} · {pretty} · floor {floor} of {total_floors}"
    else:
        photo = VILLAS[sum(ord(c) for c in community) % len(VILLAS)]
        tag = f"{community} · {pretty}"
    result_card(price, price * 0.8, price * 1.2, f"{pretty} · {area:,.0f} sqft · built {year_user}", photo, tag)

# ----------------------------------------------------------------------------- KPI tiles
mdf0, _ = price_map_data()
rank = int((mdf0["price"] > float(mdf0.loc[mdf0["community"] == community, "price"].iloc[0])).sum()) + 1
rate = float(options["mortgage_rate"]) / 100 / 12
n_m = 25 * 12
loan0 = price * 0.8
monthly = loan0 * rate / (1 - (1 + rate) ** -n_m) if rate > 0 else loan0 / n_m
st.markdown(
    '<div class="kg">'
    f'<div class="kpi"><div class="kl">{T("Price per sqft")}</div><div class="kv">{usd(price / area)}</div><div class="ks">AED {price * 3.6725 / area:,.0f}</div></div>'
    f'<div class="kpi"><div class="kl">{T("Estimated range")}</div><div class="kv rng" style="font-size:clamp(.98rem,1.45vw,1.3rem);line-height:2.1rem">{usd(price * 0.8)} – {usd(price * 1.2)}</div><div class="ks">{T("about 20% either side")}</div></div>'
    f'<div class="kpi"><div class="kl">{T("Community rank")}</div><div class="kv">#{rank} of {len(mdf0)}</div><div class="ks">{T("1 = most expensive")}</div></div>'
    f'<div class="kpi"><div class="kl">{T("Monthly mortgage")}</div><div class="kv">{usd(monthly)}</div><div class="ks">20% down · 25 years · {options["mortgage_rate"]}%</div></div>'
    '</div>',
    unsafe_allow_html=True,
)

# ----------------------------------------------------------------------------- insights tabs
st.markdown(f'<div id="insights"></div><div class="sec">{T("Insights")}</div>', unsafe_allow_html=True)
st.header(T("Price analysis"))
_SEC = ["🔍 " + T("Price drivers"), "⚖️ " + T("Compare"), "🏦 " + T("Mortgage"), "🗺️ " + T("Explore the map"), "🖼️ " + T("Gallery"), "ℹ️ " + T("About")]
with st.container(key="secnav"):
    sec = pick(st.pills, "Section", list(range(len(_SEC))), 0, format_func=lambda i: _SEC[i], label_visibility="collapsed", key="sec")

# ------------------------------------------------------------------ WHAT AFFECTS THE PRICE
if sec == 0:
    st.subheader("What moves the price of your property?")
    if not valid:
        st.info("Fix the floor number first.")
    else:
        alts = []

        def add(label, **over):
            alts.append((label, over))

        for v in options["view"]:
            if v != view:
                add(f"View: {v}", view=v)
        for v in options["furnishing"]:
            if v != furnishing:
                add(f"Furnishing: {v}", furnishing=v)
        for v in options["condition"]:
            if v != condition:
                add(f"Condition: {v}", condition=v)
        if parking < 6:
            add(f"Parking: {int(parking) + 1} spaces", parking=int(parking) + 1)
        if parking > 0:
            add(f"Parking: {int(parking) - 1} spaces", parking=int(parking) - 1)
        add("Chiller: " + ("not included" if chiller else "included"), chiller=not chiller)
        if year_built + 5 <= options["year_built_max"]:
            add(f"Built {int(year_built) + 5} (5 years newer)", year_built=int(year_built) + 5)
        if year_built - 10 >= options["year_built_min"]:
            add(f"Built {int(year_built) - 10} (10 years older)", year_built=int(year_built) - 10)
        if area * 1.2 <= options["area_max"]:
            add("Area +20%", area=float(area) * 1.2)
        if area * 0.8 >= options["area_min"]:
            add("Area -20%", area=float(area) * 0.8)
        if category == "apartment":
            if floor + 5 <= total_floors:
                add(f"Floor {int(floor) + 5} (5 floors higher)", floor=int(floor) + 5)
            if floor - 5 >= 0:
                add(f"Floor {int(floor) - 5} (5 floors lower)", floor=int(floor) - 5)

        rows = [mk(**o) for _, o in alts]
        alt_prices = predict_prices(rows)
        wf = pd.DataFrame({"Change": [a[0] for a in alts], "Price change (USD)": alt_prices - price})
        wf["Direction"] = np.where(wf["Price change (USD)"] >= 0, "Higher price", "Lower price")
        wf = wf.reindex(wf["Price change (USD)"].abs().sort_values(ascending=False).index).head(14)
        _mx = max(float(wf["Price change (USD)"].abs().max()), 1.0)
        _rows = "".join(
            f'<div class="dr"><div class="dt"><span>{r["Change"]}</span><b class="{"up" if r["Price change (USD)"] >= 0 else "dn"}">{"+" if r["Price change (USD)"] >= 0 else "−"}{usd(abs(r["Price change (USD)"]))}</b></div>'
            f'<div class="db"><i class="{"up" if r["Price change (USD)"] >= 0 else "dn"}" style="width:{max(2.0, abs(r["Price change (USD)"]) / _mx * 100):.1f}%"></i></div></div>'
            for _, r in wf.iterrows())
        st.markdown('<div class="drv">' + _rows + '</div>', unsafe_allow_html=True)
        st.caption(f"Each bar shows how much the estimate changes if only that one thing changes. Starting point: {usd(price)}.")

        cA, cB = st.columns(2)
        with cA:
            st.markdown("##### Price vs year built")
            ys = np.arange(int(options["year_built_min"]), int(options["year_built_max"]) + 1, 2)
            ydf = pd.DataFrame({"Year built": ys, "Price (USD)": predict_prices([mk(year_built=int(y)) for y in ys])})
            c1_ = alt.Chart(ydf).mark_line(color="#0f9fa0", strokeWidth=3, point=alt.OverlayMarkDef(color="#0f9fa0", size=40)).encode(
                x=alt.X("Year built:Q", axis=alt.Axis(format="d")), y=alt.Y("Price (USD):Q", scale=alt.Scale(zero=False), axis=alt.Axis(format="$,.0f")),
                tooltip=["Year built", alt.Tooltip("Price (USD):Q", format="$,.0f")],
            )
            st.altair_chart(style(c1_, 280), use_container_width=True)
        with cB:
            if category == "apartment":
                st.markdown("##### Price vs floor")
                fs = np.arange(0, int(total_floors) + 1)
                fdf = pd.DataFrame({"Floor": fs, "Price (USD)": predict_prices([mk(floor=int(f)) for f in fs])})
                c2_ = alt.Chart(fdf).mark_line(color="#d4a62f", strokeWidth=3, point=alt.OverlayMarkDef(color="#d4a62f", size=40)).encode(
                    x=alt.X("Floor:Q", axis=alt.Axis(format="d")), y=alt.Y("Price (USD):Q", scale=alt.Scale(zero=False), axis=alt.Axis(format="$,.0f")),
                    tooltip=["Floor", alt.Tooltip("Price (USD):Q", format="$,.0f")],
                )
                st.altair_chart(style(c2_, 280), use_container_width=True)
            else:
                st.markdown("##### Price vs size")
                sz = np.linspace(max(float(options["area_min"]), area * 0.4), min(float(options["area_max"]), area * 2.2), 30)
                sdf = pd.DataFrame({"Area (sqft)": sz, "Price (USD)": predict_prices([mk(area=float(s)) for s in sz])})
                c3_ = alt.Chart(sdf).mark_line(color="#d4a62f", strokeWidth=3, point=alt.OverlayMarkDef(color="#d4a62f", size=40)).encode(
                    x="Area (sqft):Q", y=alt.Y("Price (USD):Q", scale=alt.Scale(zero=False), axis=alt.Axis(format="$,.0f")),
                    tooltip=[alt.Tooltip("Area (sqft):Q", format=",.0f"), alt.Tooltip("Price (USD):Q", format="$,.0f")],
                )
                st.altair_chart(style(c3_, 280), use_container_width=True)

# ------------------------------------------------------------------ COMPARE COMMUNITIES
if sec == 1:
    st.subheader("Compare communities")
    defaults = [community] + [c for c in options["communities"] if c != community][:2]
    picks = st.multiselect("Choose up to 4 communities", options["communities"], default=defaults, max_selections=4)
    if not valid:
        st.info("Fix the floor number first.")
    elif not picks:
        st.info("Pick at least one community.")
    else:
        sz = np.linspace(max(float(options["area_min"]), area * 0.4), min(float(options["area_max"]), area * 2.2), 24)
        frames = []
        for c in picks:
            pr = predict_prices([mk(community=c, area=float(s)) for s in sz])
            frames.append(pd.DataFrame({"Area (sqft)": sz, "Price (USD)": pr, "Community": c}))
        cdf = pd.concat(frames)
        lc = alt.Chart(cdf).mark_line(strokeWidth=3).encode(
            x=alt.X("Area (sqft):Q", scale=alt.Scale(zero=False)), y=alt.Y("Price (USD):Q", scale=alt.Scale(zero=False), axis=alt.Axis(format="$,.0f")),
            color=alt.Color("Community:N", scale=alt.Scale(range=["#0f9fa0", "#d4a62f", "#ff6b7a", "#9b8cff"]), legend=alt.Legend(orient="bottom", title=None, columns=2)),
            tooltip=["Community", alt.Tooltip("Area (sqft):Q", format=",.0f"), alt.Tooltip("Price (USD):Q", format="$,.0f")],
        )
        st.altair_chart(style(lc, 360), use_container_width=True)
        now = pd.DataFrame({"Community": picks, "Price (USD)": predict_prices([mk(community=c) for c in picks])}).sort_values("Price (USD)", ascending=False)
        bc = alt.Chart(now).mark_bar(cornerRadiusEnd=6, size=24, color="#0f9fa0").encode(
            y=alt.Y("Community:N", sort="-x", title=None), x=alt.X("Price (USD):Q", axis=alt.Axis(format="$,.0f")),
            tooltip=["Community", alt.Tooltip("Price (USD):Q", format="$,.0f")],
        )
        st.markdown(f"##### Same {pretty}, {area:,.0f} sqft, in each community")
        st.altair_chart(style(bc, 60 + 46 * len(now)), use_container_width=True)

    mdf1, mt1 = price_map_data()
    st.markdown("##### All 84 communities, cheapest to most expensive")
    top = mdf1.sort_values("price", ascending=False)
    cc = alt.Chart(top).mark_bar(color="#0f9fa0", cornerRadiusTopLeft=3, cornerRadiusTopRight=3).encode(
        x=alt.X("community:N", sort=None, title=None, axis=alt.Axis(labels=False, ticks=False)),
        y=alt.Y("price:Q", title="Estimated price (USD)", axis=alt.Axis(format="$,.0f")),
        color=alt.condition(alt.datum.community == community, alt.value("#d4a62f"), alt.value("#0f9fa088")),
        tooltip=["community", alt.Tooltip("price:Q", format="$,.0f")],
    )
    st.altair_chart(style(cc, 300), use_container_width=True)
    st.caption(f"Standard property for every community: {mt1.replace('_', ' ')}, 1,000 sqft, built 2018. Your community is red.")

# ------------------------------------------------------------------ MORTGAGE
if sec == 2:
    st.subheader("Mortgage calculator")
    default_price = int(price) if price else 400000
    m1, m2 = st.columns([1, 1.3], gap="large")
    with m1:
        mp = st.number_input("Property price (USD)", min_value=50000, max_value=50000000, value=max(50000, default_price), step=10000)
        down = st.slider("Down payment (%)", 10, 60, 20)
        rate_in = st.slider("Interest rate (% per year)", 1.0, 10.0, float(options["mortgage_rate"]), 0.05)
        yrs = st.slider("Loan length (years)", 5, 30, 25)
    loan = mp * (1 - down / 100)
    r = rate_in / 100 / 12
    nn = yrs * 12
    pay = loan * r / (1 - (1 + r) ** -nn) if r > 0 else loan / nn
    total = pay * nn
    interest = total - loan
    with m2:
        st.markdown(
            '<div class="kg3">'
            f'<div class="kpi"><div class="kl">Monthly payment</div><div class="kv">{usd(pay)}</div><div class="ks">AED {pay * 3.6725:,.0f}</div></div>'
            f'<div class="kpi"><div class="kl">Loan amount</div><div class="kv">{usd(loan)}</div><div class="ks">down payment {usd(mp - loan)}</div></div>'
            f'<div class="kpi"><div class="kl">Total interest</div><div class="kv">{usd(interest)}</div><div class="ks">over {yrs} years</div></div>'
            '</div>', unsafe_allow_html=True)
        st.write("")
        pie = pd.DataFrame({"Part": ["Principal (loan)", "Interest"], "USD": [loan, interest]})
        donut = alt.Chart(pie).mark_arc(innerRadius=62, outerRadius=105).encode(
            theta="USD:Q", color=alt.Color("Part:N", scale=alt.Scale(domain=["Principal (loan)", "Interest"], range=["#0f9fa0", "#d4a62f"]), legend=alt.Legend(orient="bottom", title=None)),
            tooltip=["Part", alt.Tooltip("USD:Q", format="$,.0f")],
        )
        st.altair_chart(style(donut, 260), use_container_width=True)
    bal = []
    rem = loan
    for y in range(0, yrs + 1):
        bal.append({"Year": y, "Balance (USD)": rem})
        for _ in range(12):
            if y == yrs:
                break
            rem = rem * (1 + r) - pay
    bdf = pd.DataFrame(bal)
    bdf["Balance (USD)"] = bdf["Balance (USD)"].clip(lower=0)
    bc2 = alt.Chart(bdf).mark_area(line={"color": "#d4a62f", "strokeWidth": 3}, color="#d4a62f22").encode(
        x=alt.X("Year:Q", axis=alt.Axis(format="d")), y=alt.Y("Balance (USD):Q", axis=alt.Axis(format="$,.0f")),
        tooltip=["Year", alt.Tooltip("Balance (USD):Q", format="$,.0f")],
    )
    st.markdown("##### How the loan balance goes down")
    st.altair_chart(style(bc2, 260), use_container_width=True)
    st.caption("A simple calculator for learning. Real bank offers include fees and different rules.")


def rgb_hex(c):
    return "#%02x%02x%02x" % tuple(int(v) for v in c[:3])


_PANEL_CSS = """
.ui{position:absolute;left:10px;top:10px;z-index:1000;width:min(400px,calc(100% - 20px))}
.sbox{display:flex;align-items:center;gap:8px;background:#fff;border-radius:14px;box-shadow:0 6px 20px rgba(20,40,90,.28);padding:0 10px 0 14px;height:46px}
.sbox .si{font-size:1rem;opacity:.7}
.sbox input{flex:1;min-width:0;border:none;outline:none;background:transparent;font-size:16px;color:#0f1b33;font-family:inherit}
.sbox input::placeholder{color:#7b8aa3}
.qc{display:none;border:none;background:#eef2f8;color:#44536e;width:26px;height:26px;border-radius:50%;font-size:.8rem;cursor:pointer;padding:0}
.sug{display:none;background:#fff;border-radius:14px;margin-top:6px;box-shadow:0 10px 26px rgba(20,40,90,.3);overflow:hidden}
.sug .dym{padding:9px 14px 3px;font-size:.72rem;letter-spacing:.08em;text-transform:uppercase;color:#b07d0a;font-weight:800}
.sug .it{display:flex;justify-content:space-between;gap:10px;padding:12px 14px;cursor:pointer;color:#0f1b33;font-weight:600;border-top:1px solid #eef2f8}
.sug .it:first-of-type{border-top:none}
.sug .it:hover,.sug .it:active{background:#fff6dc}
.sug .it span{color:#b07d0a;font-weight:800;white-space:nowrap}
.sug .no{padding:12px 14px;color:#6b7b95;font-size:.9rem}
.chips{display:flex;flex-wrap:wrap;gap:6px;margin-top:8px}
.chip{border:none;background:rgba(255,255,255,.97);border-radius:999px;padding:9px 13px;font-weight:700;font-size:.86rem;color:#33415c;box-shadow:0 3px 10px rgba(20,40,90,.25);cursor:pointer;font-family:inherit;line-height:1}
.chip.on{background:linear-gradient(120deg,#f6dc8c,#d4a62f);color:#231a05}
#stat{position:absolute;left:10px;bottom:10px;z-index:1000;background:rgba(15,27,51,.72);color:#fff;font-size:11px;padding:4px 9px;border-radius:8px;max-width:64%;pointer-events:none}
#err{display:none;position:absolute;left:50%;top:50%;transform:translate(-50%,-50%);background:#fff;padding:18px 22px;border-radius:14px;box-shadow:0 8px 28px rgba(0,0,0,.25);color:#0f1b33;z-index:2000;text-align:center;width:min(86%,360px)}
@media (max-width:420px){.chip{padding:9px 10px;font-size:.78rem}}
"""

_PANEL_HTML = """
<div class="ui" id="ui">
 <div class="sbox"><span class="si">🔍</span><input id="q" type="text" placeholder="Find a community (typos are OK)" autocomplete="off" autocapitalize="off" spellcheck="false"><button id="qc" class="qc">✕</button></div>
 <div id="sug" class="sug"></div>
 <div class="chips"><button id="b-day" class="chip on">☀️ Day</button><button id="b-night" class="chip">🌙 Night</button><button id="b-sat" class="chip">🛰️ Satellite</button><button id="tw" class="chip on" title="Show or hide price towers">🏙️</button><button id="ov" class="chip" title="Overview of Dubai">🧭</button></div>
</div>
<div id="stat"></div>
<div id="err"></div>
"""

# Map tile providers (no API key needed). If one is blocked, the next one is tried automatically.
_PROV_JS = r"""
var ESRI='https://server.arcgisonline.com/ArcGIS/rest/services/';
var P={
 day:[{t:ESRI+'World_Street_Map/MapServer/tile/{z}/{y}/{x}',z:19,a:'Tiles &copy; Esri',bg:'#e9eef7'},
      {t:'https://{s}.basemaps.cartocdn.com/light_all/{z}/{x}/{y}.png',sub:'abcd',z:19,a:'&copy; OpenStreetMap contributors &copy; CARTO',bg:'#e9eef7'},
      {t:'https://tile.openstreetmap.org/{z}/{x}/{y}.png',z:19,a:'&copy; OpenStreetMap contributors',bg:'#e9eef7'}],
 night:[{t:ESRI+'Canvas/World_Dark_Gray_Base/MapServer/tile/{z}/{y}/{x}',z:16,a:'Tiles &copy; Esri',bg:'#0e1424'},
      {t:'https://{s}.basemaps.cartocdn.com/dark_all/{z}/{x}/{y}.png',sub:'abcd',z:19,a:'&copy; OpenStreetMap contributors &copy; CARTO',bg:'#0e1424'},
      {t:'https://tile.openstreetmap.org/{z}/{x}/{y}.png',z:19,a:'&copy; OpenStreetMap contributors',bg:'#0e1424',dk:1}],
 sat:[{t:ESRI+'World_Imagery/MapServer/tile/{z}/{y}/{x}',z:19,a:'Imagery &copy; Esri',bg:'#0e1424'}]
};
"""

# Tower + label drawing shared by both map engines. Needs: CIRC, LABELS, SEL, Z0, SC (scale), and a project(lonlat) function.
_TOWER_JS = r"""
var showT=true, HIT=[], BYNAME={};
CIRC.forEach(function(f){BYNAME[f.properties.name]=f.properties;});
function hexRGB(h){h=h.replace('#','');return [parseInt(h.substr(0,2),16),parseInt(h.substr(2,2),16),parseInt(h.substr(4,2),16)];}
function shade(c,k){return 'rgb('+Math.max(0,Math.min(255,Math.round(c[0]*k)))+','+Math.max(0,Math.min(255,Math.round(c[1]*k)))+','+Math.max(0,Math.min(255,Math.round(c[2]*k)))+')';}
function tdims(n,z){var k=Math.max(0.5,Math.min(1.5,Math.pow(2,(z-Z0)*0.8)))*SC;return {h:(34+n*150)*k,w:(15+n*9)*k};}
function rr(cx,x,y,w,h,r){cx.beginPath();cx.moveTo(x+r,y);cx.lineTo(x+w-r,y);cx.quadraticCurveTo(x+w,y,x+w,y+r);cx.lineTo(x+w,y+h-r);cx.quadraticCurveTo(x+w,y+h,x+w-r,y+h);cx.lineTo(x+r,y+h);cx.quadraticCurveTo(x,y+h,x,y+h-r);cx.lineTo(x,y+r);cx.quadraticCurveTo(x,y,x+r,y);cx.closePath();}
function drawAll(cx,W,H,proj,z,night){
  cx.clearRect(0,0,W,H);HIT=[];var list=[];
  CIRC.forEach(function(f){var q=proj(f.geometry.coordinates);if(q.x<-60||q.x>W+60||q.y<-240||q.y>H+60)return;list.push({p:f.properties,x:q.x,y:q.y});});
  list.sort(function(a,b){return a.y-b.y;});
  var tops={};
  list.forEach(function(it){
    var p=it.p,d=tdims(p.n,z),w=d.w,h=d.h,c=hexRGB(p.color),x=it.x,y=it.y,dx=w*0.42,dy=w*0.2,isSel=p.sel===1;
    var spire=p.n>0.55?Math.max(8,h*0.18):0;tops[p.name]={x:x,y:y-h-spire-dy};
    if(!showT&&!isSel){return;}
    var g=cx.createRadialGradient(x,y,2,x,y,w*1.9);g.addColorStop(0,'rgba('+c[0]+','+c[1]+','+c[2]+','+(night?0.55:0.35)+')');g.addColorStop(1,'rgba('+c[0]+','+c[1]+','+c[2]+',0)');
    cx.fillStyle=g;cx.beginPath();cx.ellipse(x,y,w*1.9,w*0.8,0,0,6.283);cx.fill();
    var pw=w*1.45,ph=Math.max(5,h*0.1);
    cx.fillStyle=shade(c,night?0.55:0.8);cx.fillRect(x-pw/2,y-ph,pw,ph);
    cx.fillStyle=shade(c,night?0.38:0.6);cx.beginPath();cx.moveTo(x+pw/2,y-ph);cx.lineTo(x+pw/2+dx*0.8,y-ph-dy*0.8);cx.lineTo(x+pw/2+dx*0.8,y-dy*0.8);cx.lineTo(x+pw/2,y);cx.fill();
    var bx=x-w/2,by=y-ph,bh=h-ph;
    var gr=cx.createLinearGradient(0,by-bh,0,by);gr.addColorStop(0,shade(c,night?1.25:1.18));gr.addColorStop(1,shade(c,night?0.7:0.86));
    cx.fillStyle=gr;cx.fillRect(bx,by-bh,w,bh);
    cx.fillStyle=shade(c,night?0.42:0.58);cx.beginPath();cx.moveTo(bx+w,by-bh);cx.lineTo(bx+w+dx,by-bh-dy);cx.lineTo(bx+w+dx,by-dy);cx.lineTo(bx+w,by);cx.fill();
    cx.fillStyle=shade(c,night?1.5:1.35);cx.beginPath();cx.moveTo(bx,by-bh);cx.lineTo(bx+dx,by-bh-dy);cx.lineTo(bx+w+dx,by-bh-dy);cx.lineTo(bx+w,by-bh);cx.fill();
    var rows=Math.max(3,Math.floor(bh/6.5)),cols=Math.max(2,Math.floor(w/5.5)),cw=w/(cols+1),rh=bh/(rows+1);
    for(var r=1;r<=rows;r++){for(var k=1;k<=cols;k++){
      var seed=Math.sin((r*13.7+k*7.1+p.rank*3.3))*10000;seed=seed-Math.floor(seed);
      if(night){cx.fillStyle=seed>0.38?(seed>0.8?'rgba(255,236,170,.98)':'rgba(255,214,120,.85)'):'rgba(20,28,50,.55)';}
      else{cx.fillStyle=seed>0.5?'rgba(255,255,255,.55)':'rgba(255,255,255,.22)';}
      cx.fillRect(bx+k*cw-1.3,by-bh+r*rh-1.6,2.6,3.2);}}
    if(spire){cx.strokeStyle=night?'#ffe9a8':'#f2d27a';cx.lineWidth=Math.max(1.4,w*0.07);cx.beginPath();cx.moveTo(bx+w/2+dx/2,by-bh-dy/2);cx.lineTo(bx+w/2+dx/2,by-bh-dy/2-spire);cx.stroke();
      cx.fillStyle='#ffd45a';cx.beginPath();cx.arc(bx+w/2+dx/2,by-bh-dy/2-spire,Math.max(1.8,w*0.1),0,6.283);cx.fill();}
    if(isSel){cx.strokeStyle=night?'#ffe08a':'#c8921b';cx.lineWidth=2.6;cx.strokeRect(bx-4,by-bh-6,w+dx+8,bh+ph+10);}
    HIT.push({n:p.name,x0:x-pw/2,x1:bx+w+dx+4,y0:by-bh-14,y1:y+4,p:p});
  });
  // name + price labels above the towers (never overlapping each other)
  var want=[],seen={};
  CIRC.forEach(function(f){if(f.properties.sel===1&&!seen[f.properties.name]){seen[f.properties.name]=1;want.push({n:f.properties.name,t:f.properties.label});}});
  LABELS.forEach(function(l){if(!seen[l.n]){seen[l.n]=1;want.push({n:l.n,t:l.t});}});
  var used=[[0,0,(W<700?W:410),118]];cx.font='700 '+Math.round(12*Math.max(SC,0.9))+'px Segoe UI,system-ui,sans-serif';cx.textBaseline='middle';
  want.forEach(function(l){var t=tops[l.n];if(!t)return;
    var a=l.n,b=l.t?('  '+l.t):'',wa=cx.measureText(a).width,wb=cx.measureText(b).width,bw=wa+wb+18,bh2=24,bx2=t.x-bw/2,by2=t.y-bh2-8;
    if(bx2<4)bx2=4;if(bx2+bw>W-4)bx2=W-4-bw;if(by2<4)return;
    for(var i=0;i<used.length;i++){var u=used[i];if(bx2<u[0]+u[2]&&bx2+bw>u[0]&&by2<u[1]+u[3]&&by2+bh2>u[1])return;}
    used.push([bx2,by2,bw,bh2]);
    cx.shadowColor='rgba(0,0,0,.3)';cx.shadowBlur=8;cx.fillStyle=night?'rgba(12,20,40,.93)':'#fff';rr(cx,bx2,by2,bw,bh2,9);cx.fill();cx.shadowBlur=0;
    if(night){cx.strokeStyle='rgba(246,220,140,.6)';cx.lineWidth=1;cx.stroke();}
    cx.fillStyle=night?'#fff':'#0f1b33';cx.fillText(a,bx2+9,by2+bh2/2+0.5);
    cx.fillStyle=night?'#f6dc8c':'#b07d0a';cx.fillText(b,bx2+9+wa,by2+bh2/2+0.5);});
}
function hitAt(pt){for(var i=HIT.length-1;i>=0;i--){var h=HIT[i];if(pt.x>=h.x0&&pt.x<=h.x1&&pt.y>=h.y0&&pt.y<=h.y1)return h;}return null;}
function coordsOf(n){for(var i=0;i<CIRC.length;i++){if(CIRC[i].properties.name===n)return CIRC[i].geometry.coordinates;}}
function popOff(p,z){return -Math.round(tdims(p.n,z).h+((p.n>0.55)?tdims(p.n,z).h*0.18:0)+12);}
function popupHTML(p){return '<b>'+p.name+'</b><br>'+p.price+' &middot; '+p.aed+'<br>Price rank: #'+p.rank;}
function showErr(t){var e=document.getElementById('err');e.style.display='block';e.innerHTML='Map problem:<br>'+t;}
function setSel(name){CIRC.forEach(function(f){f.properties.sel=(f.properties.name===name)?1:0;});}
/* ---------- typo-tolerant search: TF-IDF on 3-letter pieces + cosine similarity + edit distance ---------- */
var NM=NAMES.map(function(n){return n.n;});
function norm(s){return String(s).toLowerCase().replace(/[^a-z0-9 ]+/g,' ').replace(/\s+/g,' ').trim();}
function grams(s){s=' '+norm(s)+' ';var g={};for(var i=0;i<s.length-2;i++){var t=s.substr(i,3);g[t]=(g[t]||0)+1;}return g;}
var DF={},GV=NM.map(function(n){var g=grams(n);for(var k in g){DF[k]=(DF[k]||0)+1;}return g;});
function idf(k){return Math.log((NM.length+1)/((DF[k]||0)+1))+1;}
function vec(g){var v={},n=0;for(var k in g){var w=g[k]*idf(k);v[k]=w;n+=w*w;}return {v:v,n:Math.sqrt(n)||1};}
var NV=GV.map(vec);
function lev(a,b){var m=a.length,n=b.length,i,j;if(!m)return n;if(!n)return m;var p=[];for(j=0;j<=n;j++)p[j]=j;
  for(i=1;i<=m;i++){var c=[i];for(j=1;j<=n;j++){c[j]=Math.min(p[j]+1,c[j-1]+1,p[j-1]+(a.charAt(i-1)===b.charAt(j-1)?0:1));}p=c;}return p[n];}
function search(q){q=norm(q);if(!q)return [];var qv=vec(grams(q)),out=[];
  NM.forEach(function(name,i){var nn=norm(name),dot=0;for(var k in qv.v){if(NV[i].v[k]){dot+=qv.v[k]*NV[i].v[k];}}
    var cos=dot/(qv.n*NV[i].n),l=1-lev(q,nn)/Math.max(q.length,nn.length),pos=nn.indexOf(q),bonus=pos===0?0.35:(pos>0?0.25:0);
    out.push({n:name,s:0.55*cos+0.45*l+bonus,exact:pos>=0});});
  out.sort(function(a,b){return b.s-a.s;});return out.filter(function(o){return o.s>0.32;}).slice(0,5);}
var qi=document.getElementById('q'),qc=document.getElementById('qc'),sug=document.getElementById('sug');
function renderSug(){var v=qi.value;qc.style.display=v?'block':'none';
  if(!v.trim()){sug.style.display='none';return;}
  var r=search(v);
  if(!r.length){sug.innerHTML='<div class="no">No community found. Try another spelling.</div>';sug.style.display='block';return;}
  var h=r[0].exact?'':'<div class="dym">Did you mean</div>';
  r.forEach(function(o){var p=BYNAME[o.n]||{};h+='<div class="it" data-n="'+o.n.replace(/"/g,'&quot;')+'">'+o.n+'<span>'+(p.label||'')+'</span></div>';});
  sug.innerHTML=h;sug.style.display='block';}
qi.addEventListener('input',renderSug);qi.addEventListener('focus',renderSug);
qc.onclick=function(){qi.value='';renderSug();qi.focus();};
qi.addEventListener('keydown',function(e){if(e.key==='Enter'){var r=search(qi.value);if(r.length){pick(r[0].n);}}});
sug.addEventListener('click',function(e){var t=e.target.closest('.it');if(t){pick(t.getAttribute('data-n'));}});
function pick(name){qi.value=name;qc.style.display='block';sug.style.display='none';qi.blur();setSel(name);goTo(name);}
"""


def _map_html_maplibre():
    return """
<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<link href="https://cdn.jsdelivr.net/npm/maplibre-gl@4.7.1/dist/maplibre-gl.css" rel="stylesheet">
<script src="https://cdn.jsdelivr.net/npm/maplibre-gl@4.7.1/dist/maplibre-gl.js"></script>
<style>
html,body{margin:0;height:100%;font-family:'Segoe UI',system-ui,sans-serif;background:#dfe7f3}
#map{position:absolute;inset:0}
#tc{position:absolute;inset:0;width:100%;height:100%;pointer-events:none;z-index:2}
.maplibregl-popup-content{border-radius:12px;padding:12px 16px;font-size:14px;color:#0f1b33}
__PANEL_CSS__
</style></head><body>
<div id="map"></div>
<canvas id="tc"></canvas>
__PANEL_HTML__
<script>
var CIRC=__CIRC__, NAMES=__NAMES__, LABELS=__LABELS__, START=__START__, SEL=__SEL__, Z0=10.3, SC=1;
__PROV_JS__
__TOWER_JS__
function mkStyle(m,i){var p=P[m][i];var o={version:8,sources:{},layers:[{id:'bgc',type:'background',paint:{'background-color':p.bg}}]};
  var tiles=p.sub?p.sub.split('').map(function(h){return p.t.replace('{s}',h);}):[p.t];
  o.sources.base={type:'raster',tiles:tiles,tileSize:256,maxzoom:p.z,attribution:p.a};
  o.layers.push({id:'base',type:'raster',source:'base',paint:p.dk?{'raster-saturation':-0.9,'raster-brightness-max':0.38,'raster-contrast':0.25,'raster-hue-rotate':200}:{}});return o;}
var fbi={day:0,night:0,sat:0}, tileOk=0, tileBad=0, mode='day', okLoad=false;
var map=new maplibregl.Map({container:'map',style:mkStyle('day',0),center:[START[1],START[0]],zoom:10.3,pitch:58,bearing:-18,antialias:true,maxPitch:80});
function status(){document.getElementById('stat').textContent='Map ready · '+CIRC.length+' communities'+(fbi[mode]?' · backup map '+fbi[mode]:'')+(tileBad&&!tileOk?' · tiles blocked':'');}
map.on('data',function(e){if(e.dataType==='source'&&e.tile&&e.sourceId==='base'){tileOk++;}});
map.on('error',function(e){
  if(e&&e.tile&&e.sourceId==='base'){tileBad++;
    if(tileBad>=4&&tileOk===0&&fbi[mode]<P[mode].length-1){fbi[mode]++;tileBad=0;map.setStyle(mkStyle(mode,fbi[mode]),{diff:false});}
  }
});
map.on('idle',status);
map.addControl(new maplibregl.NavigationControl({visualizePitch:true}),'top-right');
map.addControl(new maplibregl.FullscreenControl(),'top-right');
setTimeout(function(){if(!okLoad){showErr('The map did not start. Please refresh the page.');}},20000);
function addAll(){
  okLoad=true;var night=(mode==='night'||mode==='sat');
  try{
    map.addSource('c',{type:'geojson',data:{type:'FeatureCollection',features:CIRC}});
    map.addLayer({id:'cglow',type:'circle',source:'c',paint:{'circle-radius':['interpolate',['linear'],['zoom'],8,12,12,24,15,36],'circle-color':['get','color'],'circle-opacity':night?0.32:0.22,'circle-blur':0.9}});
  }catch(e){}
  try{
    map.addSource('ofm',{type:'vector',url:'https://tiles.openfreemap.org/planet'});
    map.addLayer({id:'bld3d',type:'fill-extrusion',source:'ofm','source-layer':'building',minzoom:13.5,paint:{
      'fill-extrusion-color':night?'#7d8fb8':'#cfd8e8','fill-extrusion-height':['coalesce',['get','render_height'],12],
      'fill-extrusion-base':['coalesce',['get','render_min_height'],0],'fill-extrusion-opacity':night?0.88:0.92}},'cglow');
  }catch(e){}
}
map.on('style.load',function(){if(!map.getSource('c')){addAll();}});
var cv=document.getElementById('tc'), cx=cv.getContext('2d');
function draw(){
  var dpr=window.devicePixelRatio||1,W=map.getContainer().clientWidth,H=map.getContainer().clientHeight;
  if(cv.width!==Math.round(W*dpr)||cv.height!==Math.round(H*dpr)){cv.width=Math.round(W*dpr);cv.height=Math.round(H*dpr);}
  cx.setTransform(dpr,0,0,dpr,0,0);
  drawAll(cx,W,H,function(c){return map.project(c);},map.getZoom(),mode==='night'||mode==='sat');
}
map.on('render',draw);
map.on('click',function(e){var h=hitAt(e.point);if(!h)return;new maplibregl.Popup({offset:[0,popOff(h.p,map.getZoom())]}).setLngLat(coordsOf(h.p.name)).setHTML(popupHTML(h.p)).addTo(map);});
map.on('mousemove',function(e){map.getCanvas().style.cursor=hitAt(e.point)?'pointer':'';});
window.addEventListener('resize',draw);
function setMode(m){
  mode=m;document.body.className=(m==='night'||m==='sat')?'night':'';
  ['day','night','sat'].forEach(function(k){document.getElementById('b-'+k).className='chip'+(k===m?' on':'');});
  tileOk=0;tileBad=0;fbi[m]=0;map.setStyle(mkStyle(m,0),{diff:false});
}
document.getElementById('b-day').onclick=function(){setMode('day');};
document.getElementById('b-night').onclick=function(){setMode('night');};
document.getElementById('b-sat').onclick=function(){setMode('sat');};
document.getElementById('tw').onclick=function(){showT=!showT;this.className='chip'+(showT?' on':'');draw();};
function goTo(name){var n=NAMES.find(function(x){return x.n===name;});if(!n)return;
  map.flyTo({center:[n.lon,n.lat],zoom:15.4,pitch:65,bearing:-20,duration:2600});
  map.once('moveend',function(){var p=BYNAME[name];if(p){new maplibregl.Popup({offset:[0,popOff(p,map.getZoom())]}).setLngLat([n.lon,n.lat]).setHTML(popupHTML(p)).addTo(map);}});}
document.getElementById('ov').onclick=function(){map.flyTo({center:[55.2,25.12],zoom:9.8,pitch:55,bearing:-15,duration:2200});};
</script></body></html>"""


def _map_html_leaflet():
    return """
<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<link href="https://cdn.jsdelivr.net/npm/leaflet@1.9.4/dist/leaflet.css" rel="stylesheet">
<script src="https://cdn.jsdelivr.net/npm/leaflet@1.9.4/dist/leaflet.js"></script>
<style>
html,body{margin:0;height:100%;font-family:'Segoe UI',system-ui,sans-serif;background:#dfe7f3}
#map{position:absolute;inset:0;background:#e9eef7}
.night #map{background:#0e1424}
#tc{position:absolute;inset:0;width:100%;height:100%;pointer-events:none;z-index:500}
.fbn .leaflet-tile-pane{filter:invert(1) hue-rotate(185deg) saturate(.5) brightness(.8)}
.leaflet-popup-content{font-size:14px;color:#0f1b33;margin:12px 16px}
.leaflet-control-zoom a{width:36px!important;height:36px!important;line-height:36px!important;font-size:20px!important}
.leaflet-bottom{z-index:900}
__PANEL_CSS__
#stat{bottom:30px}
</style></head><body>
<div id="map"></div>
<canvas id="tc"></canvas>
__PANEL_HTML__
<script>
var CIRC=__CIRC__, NAMES=__NAMES__, LABELS=__LABELS__, START=__START__, SEL=__SEL__, Z0=10, SC=(window.innerWidth<700?0.58:1);
__PROV_JS__
__TOWER_JS__
if(typeof L==='undefined'){showErr('The map library could not load. Please check your internet and refresh.');}
else{
var map=L.map('map',{zoomControl:false,center:[25.13,55.22],zoom:10,minZoom:8,maxZoom:18,zoomSnap:0.5,zoomDelta:0.5,wheelPxPerZoomLevel:90});
L.control.zoom({position:'bottomright'}).addTo(map);
var mode='day',layer=null,tileOk=0,tileBad=0,fbi={day:0,night:0,sat:0};
function status(){document.getElementById('stat').textContent='Map ready · '+CIRC.length+' communities'+(fbi[mode]?' · backup map '+fbi[mode]:'')+(tileBad&&!tileOk?' · tiles blocked':'');}
function useLayer(m,i){
  var p=P[m][i];
  if(layer){map.removeLayer(layer);}
  document.getElementById('map').className=p.dk?'fbn':'';
  layer=L.tileLayer(p.t,{subdomains:p.sub||'abc',maxZoom:18,maxNativeZoom:p.z,attribution:p.a}).addTo(map);
  layer.on('tileload',function(){tileOk++;});
  layer.on('tileerror',function(){tileBad++;
    if(tileBad>=4&&tileOk===0&&fbi[m]<P[m].length-1){fbi[m]++;tileBad=0;useLayer(m,fbi[m]);}});
  layer.on('load',status);
}
function setMode(m){
  mode=m;document.body.className=(m==='night'||m==='sat')?'night':'';
  ['day','night','sat'].forEach(function(k){document.getElementById('b-'+k).className='chip'+(k===m?' on':'');});
  tileOk=0;tileBad=0;fbi[m]=0;useLayer(m,0);draw();
}
var cv=document.getElementById('tc'), cx=cv.getContext('2d');
function draw(){
  var s=map.getSize(),dpr=window.devicePixelRatio||1;
  if(cv.width!==Math.round(s.x*dpr)||cv.height!==Math.round(s.y*dpr)){cv.width=Math.round(s.x*dpr);cv.height=Math.round(s.y*dpr);}
  cx.setTransform(dpr,0,0,dpr,0,0);
  drawAll(cx,s.x,s.y,function(c){return map.latLngToContainerPoint([c[1],c[0]]);},map.getZoom(),mode==='night'||mode==='sat');
}
map.on('move zoom resize viewreset zoomend moveend',draw);
map.on('click',function(e){sug.style.display='none';var h=hitAt(e.containerPoint);if(!h)return;var c=coordsOf(h.p.name);L.popup({offset:[0,popOff(h.p,map.getZoom())]}).setLatLng([c[1],c[0]]).setContent(popupHTML(h.p)).openOn(map);});
map.on('mousemove',function(e){map.getContainer().style.cursor=hitAt(e.containerPoint)?'pointer':'';});
document.getElementById('b-day').onclick=function(){setMode('day');};
document.getElementById('b-night').onclick=function(){setMode('night');};
document.getElementById('b-sat').onclick=function(){setMode('sat');};
document.getElementById('tw').onclick=function(){showT=!showT;this.className='chip'+(showT?' on':'');draw();};
function goTo(name){var n=NAMES.find(function(x){return x.n===name;});if(!n)return;
  map.flyTo([n.lat,n.lon],14.5,{duration:1.8});
  map.once('moveend',function(){var p=BYNAME[name];if(p){L.popup({offset:[0,popOff(p,map.getZoom())]}).setLatLng([n.lat,n.lon]).setContent(popupHTML(p)).openOn(map);}});}
document.getElementById('ov').onclick=function(){map.flyTo([25.13,55.22],10,{duration:1.6});};
setMode('day');
status();
}
</script></body></html>"""


def interactive_map(df, selected):
    _pmin, _pmax = float(df["price"].min()), float(df["price"].max())
    feats = [
        {"type": "Feature", "geometry": {"type": "Point", "coordinates": [float(r.lon), float(r.lat)]},
         "properties": {"n": round((float(r.price) - _pmin) / max(_pmax - _pmin, 1.0), 4), "name": r.community, "price": r.price_text, "aed": r.aed_text, "label": r.label, "rank": int(r.rank),
                        "color": rgb_hex(r.color), "sel": 1 if r.community == selected else 0}}
        for r in df.itertuples()
    ]
    names = [{"n": r.community, "lon": float(r.lon), "lat": float(r.lat)} for r in df.sort_values("community").itertuples()]
    top = df.sort_values("price", ascending=False).head(8)
    labels = [{"n": r.community, "t": r.label} for r in top.itertuples()]
    sel_row = df[df["community"] == selected]
    start = [float(sel_row["lat"].iloc[0]), float(sel_row["lon"].iloc[0])] if len(sel_row) else [25.15, 55.25]

    def build(tpl, help_text):
        return (tpl.replace("__PANEL_CSS__", _PANEL_CSS).replace("__PANEL_HTML__", _PANEL_HTML)
                .replace("__PROV_JS__", _PROV_JS).replace("__TOWER_JS__", _TOWER_JS).replace("__CIRC__", json.dumps(feats)).replace("__NAMES__", json.dumps(names))
                .replace("__LABELS__", json.dumps(labels)).replace("__START__", json.dumps(start)).replace("__SEL__", json.dumps(selected)))

    desk = build(_map_html_maplibre(), "Drag to move. Scroll to zoom. Right mouse drag (or Ctrl + drag) to tilt and rotate. Zoom in close to see 3D buildings. Click a tower for its price.")
    mob = build(_map_html_leaflet(), "Drag to move. Pinch to zoom. Tap a tower to see its price.")
    # Phones and computers without WebGL get the light 2D map (works everywhere).
    # Computers get the 3D map: MapLibre needs web workers, which only run from a blob: page.
    loader = (
        "<body style='margin:0'><script>"
        "var D=" + json.dumps(desk).replace("</", "<\\/") + ",M=" + json.dumps(mob).replace("</", "<\\/") + ";"
        "var gl=false;try{var c=document.createElement('canvas');gl=!!(c.getContext('webgl2')||c.getContext('webgl'));}catch(e){}"
        "var small=window.innerWidth<760||(window.matchMedia&&matchMedia('(pointer:coarse)').matches);"
        "if(small||!gl){document.open();document.write(M);document.close();}"
        "else{location.replace(URL.createObjectURL(new Blob([D],{type:'text/html'})));}"
        "</script></body>"
    )
    components.html(loader, height=700)


# ------------------------------------------------------------------ MAP
if sec == 3:
    st.markdown(
        f'<div class="mapbanner"><div class="mb1">{T("Dubai price map")}</div>'
        '<div class="mb2">See how the model prices a standard property in every community. Taller and redder towers mean higher prices. '
        'Use the buttons on the map to switch between Day, Night and Satellite, and fly to any community.</div></div>',
        unsafe_allow_html=True,
    )
    st.markdown(f'<div class="ctl">{T("Property type shown on the map")}</div>', unsafe_allow_html=True)
    std_default = _default_map_type()
    map_type = pick(st.pills, "Property type on the map", list(types.keys()), std_default, format_func=pretty_type, label_visibility="collapsed")
    mdf, mtype = price_map_data(map_type)
    pmin, pmax = float(mdf["price"].min()), float(mdf["price"].max())
    norm = ((mdf["price"] - pmin) / max(pmax - pmin, 1.0)).clip(0, 1)

    def ramp(n):  # teal -> gold -> red
        if n < 0.5:
            t = n / 0.5
            return [int(15 + (255 - 15) * t), 200, int(190 - (190 - 60) * t), 235]
        t = (n - 0.5) / 0.5
        return [255, int(200 - 120 * t), int(60 - 20 * t), 240]

    mdf = mdf.assign(
        elev=(norm * 9000 + 500),
        color=[ramp(float(n)) for n in norm],
        price_text=[f"${p:,.0f}" for p in mdf["price"]],
        aed_text=[f"AED {p * 3.6725:,.0f}" for p in mdf["price"]],
        rank=mdf["price"].rank(ascending=False, method="min").astype(int),
        label=[f"${p / 1e6:,.2f}M" if p >= 1e6 else f"${p / 1e3:,.0f}K" for p in mdf["price"]],
    )
    top = mdf.sort_values("price", ascending=False).head(8)
    mp, side = st.columns([2.7, 1])
    with mp:
        interactive_map(mdf, community)
    with side:
        srow = mdf[mdf["community"] == community].iloc[0]
        st.markdown(
            f'<div class="kpi" style="margin-top:0"><div class="kl">Selected community</div><div class="kv">{community}</div>'
            f'<div class="ks">{srow["price_text"]} · rank #{int(srow["rank"])} of {len(mdf)}</div></div>',
            unsafe_allow_html=True,
        )
        st.markdown('<div class="kl" style="margin:16px 0 6px;font-size:.78rem;letter-spacing:.12em;color:#6b7b95">TOP 8 MOST EXPENSIVE</div>', unsafe_allow_html=True)
        st.markdown("".join(
            f'<div style="display:flex;justify-content:space-between;padding:9px 12px;margin-bottom:6px;border-radius:12px;background:#fff;border:1px solid #e1e8f3">'
            f'<span style="color:#0f1b33;font-weight:600">{i + 1}. {r.community}</span><span style="color:#b07d0a;font-weight:700">${r.price / 1e6:,.2f}M</span></div>'
            for i, r in enumerate(top.itertuples())), unsafe_allow_html=True)
        st.markdown(
            '<div style="margin-top:14px"><div style="height:12px;border-radius:8px;background:linear-gradient(90deg,#0fc8be,#ffc83c,#ff5028)"></div>'
            f'<div style="display:flex;justify-content:space-between;font-size:.8rem;color:#6b7b95;margin-top:4px"><span>${pmin / 1e3:,.0f}K</span><span>${pmax / 1e6:,.2f}M</span></div></div>',
            unsafe_allow_html=True,
        )
    st.caption(
        f"Each cluster of towers is one community (the tower shapes are illustrative). Height and colour show the model's estimate for the same standard "
        f"{pretty_type(mtype).lower()} ({int(mdf['size'].iloc[0]):,} sqft, built 2018). Basemap: CARTO and OpenStreetMap contributors. Satellite: Esri."
    )


# ------------------------------------------------------------------ GALLERY
def angles_for_type(k):
    cat = options["type_map"][k]["property_category"]
    br = options["type_map"][k]["bedrooms"] or 0
    if "penthouse" in k.lower():
        return [SKY["tower"], INTERIORS[0], SKY["burj"], INTERIORS[1], SKY["night"]]
    if cat != "apartment":
        v = VILLAS[br % len(VILLAS):] + VILLAS[:br % len(VILLAS)]
        return v + [INTERIORS[0]]
    i = INTERIORS[br % len(INTERIORS):] + INTERIORS[:br % len(INTERIORS)]
    return i + [MARINA_TOWERS[br % len(MARINA_TOWERS)], SKY["marina"]]


def angles_for_community(name):
    first = community_photo(name)
    pool = [SKY["burj"], SKY["marina_sunset"], SKY["sunset"], SKY["palm"], SKY["bay"], SKY["night"], SKY["panorama"], SKY["downtown"]]
    off = sum(ord(ch) for ch in name) % len(pool)
    rest = [u for u in pool[off:] + pool[:off] if u != first][:3]
    return [first] + rest + [VILLAS[off % len(VILLAS)], INTERIORS[off % len(INTERIORS)]]


@st.dialog("Photos", width="large")
def show_photos(title, sub, imgs):
    st.markdown(f"### {title}")
    st.markdown(f"**{sub}**")
    tabs = st.tabs([f"Angle {i + 1}" for i in range(len(imgs))])
    for t, u in zip(tabs, imgs):
        with t:
            st.markdown(f'<img src="{u}" style="width:100%;max-height:560px;object-fit:cover;border-radius:16px;background:#dfe7f3;min-height:240px">', unsafe_allow_html=True)
    st.caption("Illustrative photos from Unsplash and Pexels (free licences). They show Dubai in general, not this exact property.")


def photo_grid(items, key):
    for row in range(0, len(items), 3):
        cols = st.columns(3)
        for col, (imgs, title, sub) in zip(cols, items[row:row + 3]):
            with col:
                st.markdown(
                    f'<div class="gc"><div class="gi" style="background-image:url(\'{imgs[0]}\')"></div>'
                    f'<div class="gt"><b>{title}</b><span>{sub}</span></div></div>', unsafe_allow_html=True)
                if st.button("🔍 View more photos", key=f"{key}-{row}-{title}", use_container_width=True):
                    show_photos(title, sub, imgs)


if sec == 4:
    st.subheader(f"Property types in {community}")
    st.caption("Estimated prices from the model for a standard unit in your selected community. Press the button under a card to see more photos.")
    t_rows = []
    for k in types.keys():
        cat_k = types[k]["property_category"]
        sz = 1000 if cat_k == "apartment" else 2500
        pr = float(predict_prices([mk(**{"property_type": k, "area": float(sz)})])[0])
        t_rows.append((angles_for_type(k), pretty_type(k), f"{usd(pr)} · {sz:,} sqft"))
    photo_grid(t_rows, "t")

    st.subheader("Most expensive communities")
    mdf_g, _ = price_map_data(None)
    topg = mdf_g.sort_values("price", ascending=False).head(6)
    photo_grid([(angles_for_community(r.community), r.community, f"{usd(r.price)} · standard flat") for r in topg.itertuples()], "e")

    st.subheader("Most affordable communities")
    lowg = mdf_g.sort_values("price").head(6)
    photo_grid([(angles_for_community(r.community), r.community, f"{usd(r.price)} · standard flat") for r in lowg.itertuples()], "a")
    st.caption("Photos are illustrative (Unsplash and Pexels, free licences). They show Dubai in general, not these exact properties.")


# ------------------------------------------------------------------ ABOUT
if sec == 5:
    st.subheader("About FairPrice Property")
    st.markdown(
        """
<div class="abouthero">
<div class="ah1">A data science project that turns property data into a clear price estimate.</div>
<div class="ah2">FairPrice Property answers one practical question: what should a Dubai home cost, given its location, size, age, floor, view and condition?
It was built end to end as a portfolio project, from raw data to a working web application.</div>
</div>
""",
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="kg">'
        '<div class="kpi"><div class="kl">Model</div><div class="kv">Regression</div><div class="ks">trained on log price</div></div>'
        '<div class="kpi"><div class="kl">Accuracy</div><div class="kv">80%</div><div class="ks">of estimates within 20%</div></div>'
        '<div class="kpi"><div class="kl">Typical error</div><div class="kv">10.2%</div><div class="ks">median, on unseen data</div></div>'
        '<div class="kpi"><div class="kl">Coverage</div><div class="kv">84</div><div class="ks">Dubai communities</div></div>'
        '</div>', unsafe_allow_html=True)

    st.markdown('<div class="sec">How it was built</div>', unsafe_allow_html=True)
    st.markdown(
        """
<div class="tl">
<div class="tli"><i>1</i><b>Understand the data</b><span>Explored the Kaggle listings: prices, sizes, communities, dates and missing values.</span></div>
<div class="tli"><i>2</i><b>Clean and prepare</b><span>Fixed errors and outliers, handled missing values and created features such as property age and floor ratio.</span></div>
<div class="tli"><i>3</i><b>Explore with charts</b><span>Studied what moves price: location, size, view, condition and distance to the metro.</span></div>
<div class="tli"><i>4</i><b>Train and compare models</b><span>Tested a naive baseline, linear regression and random forest, using held-out data for fair results.</span></div>
<div class="tli"><i>5</i><b>Save and serve</b><span>Saved the final model and built this Streamlit application with charts, a map and a mortgage tool.</span></div>
<div class="tli"><i>6</i><b>Publish</b><span>Version-controlled on GitHub and prepared for public deployment.</span></div>
</div>
""",
        unsafe_allow_html=True,
    )

    c1, c2 = st.columns(2)
    with c1:
        st.markdown(
            """
<div class="info"><b>What you can do here</b><br><br>
• Get an instant price estimate for any community and property type<br>
• See which factors raise or lower the price<br>
• Compare communities side by side<br>
• Plan a mortgage with a simple calculator<br>
• Explore prices across Dubai on a 3D satellite map</div>
""",
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            """
<div class="info"><b>Technology</b><br><br>
<span class="chip">Python</span><span class="chip">pandas</span><span class="chip">NumPy</span><span class="chip">scikit-learn</span>
<span class="chip">Altair</span><span class="chip">MapLibre</span><span class="chip">Streamlit</span><span class="chip">Git and GitHub</span><span class="chip">SQL</span><br><br>
<b>Author</b><br>Saqib Hassan Khan · MS Data Science student<br>
<a href="https://github.com/saqibhassankhan553/fairprice-property" target="_blank" style="color:#0f6fb5;font-weight:600">View the source code on GitHub →</a></div>
""",
            unsafe_allow_html=True,
        )
    st.markdown(
        """
<div class="info" style="margin-top:16px;border-left:5px solid #d4a62f"><b>An honest note about the data</b><br>
The data comes from a public Kaggle dataset. Its original source could not be verified, so this application should be read as a
demonstration of a complete machine learning workflow, not as market advice or an official valuation. The photographs are illustrative
stock images and do not show the properties being estimated.</div>
""",
        unsafe_allow_html=True,
    )


st.markdown(
    f'<div class="footer">{T('Built by')} Saqib Hassan Khan · Python, scikit-learn, Streamlit<br>{T('Estimate only, not a valuation.')} {CREDITS}</div>',
    unsafe_allow_html=True,
)

# ------------------------------------------------------------- menu links (scroll + open map tab)
components.html("""<script>
(function(){
  var d=window.parent.document;
  if(window.parent.__fpNav){return;}
  window.parent.__fpNav=true;
  function go(t){
    var main=d.querySelector('[data-testid="stMain"]')||d.scrollingElement;
    function to(id){var el=d.getElementById(id);if(el){el.scrollIntoView({behavior:'smooth',block:'start'});}}
    if(t==='map'){
      var pills=d.querySelectorAll('.st-key-secnav button');
      if(pills.length>=4){pills[3].click();}
      setTimeout(function(){to('insights');},700);
    } else { to(t); }
  }
  d.addEventListener('click',function(e){
    var a=e.target.closest&&e.target.closest('[data-go]');
    if(a){e.preventDefault();go(a.getAttribute('data-go'));}
  });
})();
</script>""", height=0)
