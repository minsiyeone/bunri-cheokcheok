
import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

st.set_page_config(
    page_title="분리 척척",
    page_icon="♻️",
    layout="centered"
)

# AI 모델 불러오기
@st.cache_resource
def load_model():
    return tf.keras.models.load_model(
        "bunri_cheokcheok_model.keras"
    )

model = load_model()

# AI 분류 항목
class_names = [
    "cardboard",
    "glass",
    "metal",
    "paper",
    "plastic",
    "trash"
]

# 한글 이름
korean_names = {
    "cardboard": "종이상자",
    "glass": "유리",
    "metal": "금속",
    "paper": "종이",
    "plastic": "플라스틱",
    "trash": "기타 쓰레기"
}

# 분리배출 안내
guides = {
    "cardboard": "테이프 등 다른 재질을 제거하고 펼쳐서 배출하세요.",
    "glass": "내용물을 비우고 깨끗이 헹군 뒤 지역별 유리병 기준에 따라 배출하세요.",
    "metal": "내용물을 비우고 가능한 깨끗하게 한 뒤 캔류로 배출하세요.",
    "paper": "물기에 젖지 않도록 하고 이물질을 제거해 종이류로 배출하세요.",
    "plastic": "내용물을 비우고 헹군 뒤 품목별 표시와 지역 기준에 따라 배출하세요.",
    "trash": "기타 쓰레기로 분류된 결과입니다. 실제 배출 방법은 품목별 기준을 확인하세요."
}

# 웹사이트 제목
st.title("♻️ 분리 척척")
st.subheader("AI가 알려주는 똑똑한 분리배출")
st.write("쓰레기 사진을 업로드하면 AI가 종류를 분석합니다.")

st.divider()

# 사진 업로드
uploaded_file = st.file_uploader(
    "분리배출할 쓰레기 사진을 선택하세요.",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    st.image(image, caption="업로드한 사진", use_container_width=True)

    if st.button("AI 분류하기", type="primary"):

        with st.spinner("AI가 사진을 분석하고 있습니다..."):

            resized_image = image.resize((224, 224))

            img_array = np.array(resized_image).astype("float32")

            img_array = tf.keras.applications.mobilenet_v2.preprocess_input(
                img_array
            )

            img_array = np.expand_dims(img_array, axis=0)

            predictions = model.predict(img_array, verbose=0)[0]

            best_index = int(np.argmax(predictions))
            best_class = class_names[best_index]
            confidence = float(predictions[best_index])

        st.divider()
        st.subheader("🔍 AI 분석 결과")

        st.success(
            f"분류 결과: {korean_names[best_class]}"
        )

        st.write(f"AI 예측 확률: {confidence * 100:.1f}%")

        if confidence < 0.5:
            st.warning(
                "AI가 분류 결과에 확신이 낮습니다. "
                "사진을 다시 촬영해 확인해 주세요."
            )

        st.subheader("♻️ 분리배출 방법")
        st.info(guides[best_class])

        st.caption(
            "※ AI 분석은 참고용입니다. "
            "실제 배출은 거주 지역의 분리배출 기준을 확인하세요."
        )

st.divider()
st.caption("분리 척척 | AI 기반 스마트 분리배출 안내 서비스")
