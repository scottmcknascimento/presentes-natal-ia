import os
import joblib
import pandas as pd
import streamlit as st

# 1. Configuração visual da página
st.set_page_config(
    page_title="Recomendador de Presentes de Natal | IA",
    page_icon="🎄",
    layout="wide",
)

st.title("🎄 Recomendador de Presentes de Natal com Machine Learning")
st.markdown(
    "Selecione o perfil de quem vai receber o presente para o **Random Forest** "
    "calcular as **3 melhores sugestões** com base nos padrões de compra do dataset."
)

st.divider()

# 2. Catálogo mapeando os itens previstos pelo modelo para nomes, imagens e links
# Dica: você pode trocar as URLs de imagem por caminhos locais, ex: "imagens/tenis.jpg"
CATALOGO = {
    "Sneakers": {
        "nome": "Tênis Esportivo Casual / Corrida",
        "imagem": "https://images.unsplash.com/photo-1542291026-7eec264c27ff?w=600",
        "link": "https://www.amazon.com.br/s?k=tenis+esportivo",
    },
    "Blouse": {
        "nome": "Blusa Social / Estilo Feminino",
        "imagem": "https://images.unsplash.com/photo-1564257631407-4deb25f9c8e7?w=600",
        "link": "https://www.amazon.com.br/s?k=blusa+feminina",
    },
    "Sweater": {
        "nome": "Suéter de Malha Confortável",
        "imagem": "https://images.unsplash.com/photo-1576566588028-4147f3842f27?w=600",
        "link": "https://www.amazon.com.br/s?k=sueter",
    },
    "Sunglasses": {
        "nome": "Óculos de Sol UV400",
        "imagem": "https://images.unsplash.com/photo-1572635196237-14b3f281503f?w=600",
        "link": "https://www.amazon.com.br/s?k=oculos+de+sol",
    },
    "Handbag": {
        "nome": "Bolsa de Mão / Tiracolo",
        "imagem": "https://images.unsplash.com/photo-1584917865442-de89df76afd3?w=600",
        "link": "https://www.amazon.com.br/s?k=bolsa+feminina",
    },
    "Backpack": {
        "nome": "Mochila para Dia a Dia / Viagem",
        "imagem": "https://images.unsplash.com/photo-1553062407-98eeb64c6a62?w=600",
        "link": "https://www.amazon.com.br/s?k=mochila",
    },
    "Boots": {
        "nome": "Bota / Coturno",
        "imagem": "https://images.unsplash.com/photo-1608256246200-53e635b5b65f?w=600",
        "link": "https://www.amazon.com.br/s?k=bota+calcado",
    },
    "Jacket": {
        "nome": "Jaqueta Moderna",
        "imagem": "https://images.unsplash.com/photo-1551028719-00167b16eac5?w=600",
        "link": "https://www.amazon.com.br/s?k=jaqueta",
    },
    "T-shirt": {
        "nome": "Camiseta Básica / Estampada",
        "imagem": "https://images.unsplash.com/photo-1521572163474-6864f9cf17ab?w=600",
        "link": "https://www.amazon.com.br/s?k=camiseta",
    },
    "Shoes": {
        "nome": "Sapato Clássico / Social",
        "imagem": "https://images.unsplash.com/photo-1549298916-b41d501d3772?w=600",
        "link": "https://www.amazon.com.br/s?k=sapato",
    },
}


@st.cache_resource
def carregar_modelo_e_colunas():
    if not os.path.exists("modelo_natal.pkl") or not os.path.exists("colunas.pkl"):
        return None, None
    modelo = joblib.load("modelo_natal.pkl")
    colunas = joblib.load("colunas.pkl")
    return modelo, colunas


modelo, colunas_treino = carregar_modelo_e_colunas()

if modelo is None or colunas_treino is None:
    st.error(
        "⚠️ Arquivos **modelo_natal.pkl** ou **colunas.pkl** não encontrados. "
        "Execute primeiro o `treino.py` na mesma pasta deste aplicativo."
    )
    st.stop()

# 3. Formulário de entrada para o professor testar ao vivo
with st.container(border=True):
    st.subheader("🎯 Perfil da Pessoa Presenteada")
    col1, col2, col3 = st.columns(3)

    with col1:
        genero = st.selectbox("Gênero", ["Masculino", "Feminino"])

    with col2:
        idade = st.slider("Idade", min_value=15, max_value=80, value=28)

    with col3:
        categoria = st.selectbox(
            "Gosto Pessoal / Categoria",
            ["Roupas", "Esportes", "Perfumes e Beleza"],
        )

    gerar = st.button("🎁 Sugerir Presentes", type="primary", use_container_width=True)

# 4. Inferência e exibição dos Top 3 presentes com imagem e link
if gerar:
    entrada_df = pd.DataFrame(
        [[idade, genero, categoria]],
        columns=["Age", "Gender", "Category"],
    )

    # Aplica One-Hot Encoding e alinha exatamente às colunas usadas no treino
    entrada_encoded = pd.get_dummies(
        entrada_df, columns=["Gender", "Category"], drop_first=False
    ).reindex(columns=colunas_treino, fill_value=0)

    # Calcula probabilidades para todas as classes possíveis
    probabilidades = modelo.predict_proba(entrada_encoded)[0]
    classes = modelo.classes_

    # Pega os índices dos 3 maiores valores de probabilidade
    top_n = min(3, len(classes))
    top_indices = probabilidades.argsort()[-top_n:][::-1]

    st.subheader("✨ Top 3 Recomendações do Modelo")
    cols_resultado = st.columns(top_n)

    for rank, idx in enumerate(top_indices, start=1):
        item_key = classes[idx]
        prob_pct = probabilidades[idx] * 100

        info = CATALOGO.get(
            item_key,
            {
                "nome": item_key,
                "imagem": "https://via.placeholder.com/400x300?text=Presente",
                "link": "https://www.amazon.com.br",
            },
        )

        with cols_resultado[rank - 1]:
            with st.container(border=True):
                st.image(info["imagem"], use_container_width=True)
                st.markdown(f"### {rank}º · {info['nome']}")
                st.caption(f"Item no dataset: `{item_key}`")
                st.progress(min(max(float(probabilidades[idx]), 0.0), 1.0))
                st.write(f"**Probabilidade estimada:** {prob_pct:.1f}%")
                st.link_button(
                    "🛍️ Ver Opções na Loja",
                    info["link"],
                    use_container_width=True,
                )

    with st.expander("🔍 Ver dados enviados ao modelo (para demonstração técnica)"):
        st.write("**Entrada bruta:**")
        st.dataframe(entrada_df, hide_index=True)
        st.write("**Vetor codificado enviado ao RandomForestClassifier:**")
        st.dataframe(entrada_encoded, hide_index=True)
