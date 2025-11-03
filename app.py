    import streamlit as st
    import pandas as pd
    import numpy as np
    import matplotlib.pyplot as plt
    from utils import read_uploaded_file, detect_structure, suggest_task, clean_numeric_df
    from model_manager import train_supervised, evaluate_supervised, train_unsupervised, predict_supervised, load_model
    import os

    st.set_page_config(page_title='AutoML Streamlit', layout='wide')

    st.title('AutoML Streamlit App')
    st.markdown('Upload a dataset (CSV/XLSX). The app will suggest modeling approaches and let you train models.')

    uploaded = st.file_uploader('Upload CSV or Excel file', type=['csv','xls','xlsx'])
    if uploaded is not None:
        df = read_uploaded_file(uploaded)
        st.sidebar.header('Dataset preview & BI')
        if st.sidebar.checkbox('Show dataset head'):
            st.sidebar.dataframe(df.head())
        st.sidebar.markdown(f'**Shape:** {df.shape}')
        structure = detect_structure(df)
        st.sidebar.markdown(f'**Detected structure:** {structure}')

        st.header('Business Intelligence')
        c1, c2 = st.columns([2,1])
        with c1:
            st.subheader('Summary')
            st.write(df.describe(include='all').T)
        with c2:
            st.subheader('Missing values')
            miss = df.isna().sum().sort_values(ascending=False).head(10)
            st.write(miss)

        # Task suggestion
        st.subheader('Suggested tasks')
        user_target = st.text_input('If you have a target column for supervised learning, enter its name (optional)')
        suggestions = suggest_task(df, user_target if user_target else None)
        st.write(suggestions)

        chosen = st.multiselect('Choose task(s) to perform', options=suggestions, default=suggestions[0])

        # Feature selection
        st.subheader('Feature selection & preprocessing')
        all_cols = list(df.columns)
        selected_features = st.multiselect('Select feature columns (for modeling)', options=all_cols, default=all_cols[:min(5,len(all_cols))])
        if user_target:
            if user_target not in all_cols:
                st.error('Target column not found in uploaded dataset.')
            else:
                target_col = user_target
        else:
            target_col = st.selectbox('Select target column (or choose None)', options=[None]+all_cols)

        # Prepare numeric dataframe
        numeric_df = clean_numeric_df(df, [c for c in selected_features if c is not None] + ([target_col] if target_col else []))
        st.write(f'After cleaning, {numeric_df.shape[0]} rows remain for modeling.')

        if 'supervised' in ' '.join(chosen).lower() or any('supervised' in ch for ch in chosen):
            if target_col is None:
                st.info('No target chosen — supervised training disabled until a target is provided.')
            else:
                st.subheader('Supervised training')
                X = numeric_df[selected_features].copy()
                y = numeric_df[target_col].copy()
                # detect task type
                task_type = 'classification' if (y.dtype == 'object' or y.nunique() < 20) else 'regression'
                st.write('Detected task type:', task_type)
                algo = st.selectbox('Choose algorithm', options=['auto','RandomForest','Linear/Logistic'], index=0)
                tune = st.checkbox('Enable hyperparameter tuning (GridSearchCV)', value=False)
                test_size = st.slider('Test set proportion', 0.1, 0.5, 0.2)
                if st.button('Train supervised model'):
                    from sklearn.model_selection import train_test_split
                    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=42)
                    if algo == 'auto':
                        model, path = train_supervised(X_train, y_train, task='auto', algo='auto', tune=tune)
                    elif algo == 'RandomForest':
                        if task_type=='classification':
                            from sklearn.ensemble import RandomForestClassifier
                            model = RandomForestClassifier(random_state=42)
                        else:
                            from sklearn.ensemble import RandomForestRegressor
                            model = RandomForestRegressor(random_state=42)
                        model.fit(X_train, y_train)
                        import joblib
                        path = 'models/supervised_model.joblib'
                        joblib.dump(model, path)
                    else:
                        # Linear/Logistic
                        if task_type=='classification':
                            from sklearn.linear_model import LogisticRegression
                            model = LogisticRegression(max_iter=1000)
                        else:
                            from sklearn.linear_model import LinearRegression
                            model = LinearRegression()
                        model.fit(X_train, y_train)
                        import joblib
                        path = 'models/supervised_model.joblib'
                        joblib.dump(model, path)
                    st.success(f'Model trained and saved to {path}')
                    results, preds = evaluate_supervised(model, X_test, y_test)
                    st.write('Evaluation results:')
                    st.write(results)
                    # simple feature importance if available
                    if hasattr(model, 'feature_importances_'):
                        fi = pd.Series(model.feature_importances_, index=X.columns).sort_values(ascending=False)
                        st.write('Feature importances:')
                        st.dataframe(fi.head(10))
                        st.bar_chart(fi.head(10))
                    # Save predictions
                    res_df = X_test.copy()
                    res_df['actual'] = y_test
                    res_df['predicted'] = preds
                    st.write(res_df.head())
                    st.download_button('Download predictions CSV', data=res_df.to_csv(index=False).encode('utf-8'), file_name='predictions.csv')

        if any('unsupervised' in ch for ch in chosen):
            st.subheader('Unsupervised options')
            cluster_method = st.selectbox('Method', options=['kmeans','dbscan','pca'])
            if cluster_method == 'kmeans':
                k = st.slider('Number of clusters (k)', 2, 10, 3)
            else:
                k = None
            if st.button('Run unsupervised'):
                X_unsup = clean_numeric_df(df, selected_features)
                model, labels, path = train_unsupervised(X_unsup, method=cluster_method, k=k if k else 3)
                st.success(f'Unsupervised model saved to {path}')
                st.write('Labels distribution:')
                st.write(pd.Series(labels).value_counts())
                # show first few labels appended
                out = X_unsup.copy()
                out['cluster_label'] = labels
                st.dataframe(out.head(20))
                st.download_button('Download clustering result', data=out.to_csv(index=False).encode('utf-8'), file_name='clusters.csv')

        st.info('All models saved under /models directory. You can download trained supervised model from the server if required.')
else:
    st.info('Upload a CSV/XLSX file to begin.')
