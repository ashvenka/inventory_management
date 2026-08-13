import io
import os
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import mean_squared_error
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.layers import LSTM, Dense, Input
from tensorflow.keras.models import Sequential

BASE_DIR = Path(__file__).resolve().parent
PRODUCTS_CSV = BASE_DIR / 'products_dataset.csv'
CATEGORIES_CSV = BASE_DIR / 'categories_dataset.csv'
SALES_CSV = BASE_DIR / 'sales_with_products.csv'
STOCK_MOVEMENTS_CSV = BASE_DIR / 'stock_movements.csv'

PRODUCT_COLUMNS = ['ProductID', 'ProductName', 'CategoryID', 'ProductPrice', 'ProductExpiry', 'Quantity']
MOVEMENT_COLUMNS = ['Timestamp', 'MovementType', 'ProductID', 'ProductName', 'CategoryName',
                    'QuantityChange', 'QuantityBefore', 'QuantityAfter', 'UnitPrice',
                    'TotalValue', 'EventDate']

WINDOW_SIZE = 12
TRAIN_FRACTION = 0.8
FEATURES = ['Sales', 'Month', 'Quarter']
TARGET = 'Sales'


def business_today():
    return pd.Timestamp(datetime.now().date())


def load_products():
    products = pd.read_csv(PRODUCTS_CSV)
    categories = pd.read_csv(CATEGORIES_CSV)
    merged = products.merge(categories, on='CategoryID', how='left')
    merged['ExpiryDate'] = pd.to_datetime(merged['ProductExpiry'], errors='coerce')
    merged['TotalValue'] = merged['Quantity'] * merged['ProductPrice']
    merged['IsExpired'] = merged['ExpiryDate'] < business_today()
    return merged


def save_products(products):
    temp_path = PRODUCTS_CSV.with_name(PRODUCTS_CSV.name + '.tmp')
    products[PRODUCT_COLUMNS].to_csv(temp_path, index=False)
    os.replace(temp_path, PRODUCTS_CSV)


def append_stock_movements(records):
    if not records:
        return
    frame = pd.DataFrame(records, columns=MOVEMENT_COLUMNS)
    frame.to_csv(STOCK_MOVEMENTS_CSV, mode='a', header=not STOCK_MOVEMENTS_CSV.exists(), index=False)


def read_stock_movements():
    if not STOCK_MOVEMENTS_CSV.exists():
        return pd.DataFrame(columns=MOVEMENT_COLUMNS)
    return pd.read_csv(STOCK_MOVEMENTS_CSV)


def category_lookup():
    categories = pd.read_csv(CATEGORIES_CSV)
    return categories.set_index('CategoryID')['CategoryName'].to_dict()


def record_sale(product_id, quantity, unit_price, sale_date):
    products = pd.read_csv(PRODUCTS_CSV)
    matches = products.index[products['ProductID'] == product_id]
    if len(matches) == 0:
        return False, 'Product is no longer available in the catalogue.'

    row = matches[0]
    quantity_before = int(products.at[row, 'Quantity'])
    if quantity < 1:
        return False, 'Sale quantity must be at least 1 unit.'
    if quantity > quantity_before:
        return False, f'Only {quantity_before} unit(s) in stock; cannot sell {quantity}.'

    quantity_after = quantity_before - quantity
    products.at[row, 'Quantity'] = quantity_after
    save_products(products)

    names = category_lookup()
    append_stock_movements([{
        'Timestamp': datetime.now().isoformat(timespec='seconds'),
        'MovementType': 'SALE',
        'ProductID': product_id,
        'ProductName': products.at[row, 'ProductName'],
        'CategoryName': names.get(products.at[row, 'CategoryID'], ''),
        'QuantityChange': -quantity,
        'QuantityBefore': quantity_before,
        'QuantityAfter': quantity_after,
        'UnitPrice': unit_price,
        'TotalValue': quantity * unit_price,
        'EventDate': str(sale_date),
    }])

    total = quantity * unit_price
    return True, (f'Sale recorded: {quantity} x {products.at[row, "ProductName"]} at {unit_price:.2f} each '
                  f'on {sale_date}. Total: {total:.2f}. Stock is now {quantity_after} unit(s).')


def record_restock(product_ids, quantity_to_add):
    if quantity_to_add < 1:
        return 0, 'Restock quantity must be at least 1 unit.'
    if not product_ids:
        return 0, 'Select at least one product to restock.'

    products = pd.read_csv(PRODUCTS_CSV)
    names = category_lookup()
    timestamp = datetime.now().isoformat(timespec='seconds')
    records = []

    for product_id in product_ids:
        matches = products.index[products['ProductID'] == product_id]
        if len(matches) == 0:
            continue
        row = matches[0]
        quantity_before = int(products.at[row, 'Quantity'])
        quantity_after = quantity_before + quantity_to_add
        products.at[row, 'Quantity'] = quantity_after
        records.append({
            'Timestamp': timestamp,
            'MovementType': 'RESTOCK',
            'ProductID': product_id,
            'ProductName': products.at[row, 'ProductName'],
            'CategoryName': names.get(products.at[row, 'CategoryID'], ''),
            'QuantityChange': quantity_to_add,
            'QuantityBefore': quantity_before,
            'QuantityAfter': quantity_after,
            'UnitPrice': products.at[row, 'ProductPrice'],
            'TotalValue': quantity_to_add * products.at[row, 'ProductPrice'],
            'EventDate': str(datetime.now().date()),
        })

    if not records:
        return 0, 'None of the selected products were found in the catalogue.'

    save_products(products)
    append_stock_movements(records)
    return len(records), f'Added {quantity_to_add} unit(s) to {len(records)} product(s).'


def classify_expiry(products, as_of, threshold_days):
    expiry = products['ExpiryDate']
    limit = as_of + pd.Timedelta(days=threshold_days)
    expired = expiry < as_of
    nearing = (expiry >= as_of) & (expiry <= limit)
    return expired, nearing


def create_multivariate_sequences(data, features, target, window_size, forecast_horizon):
    X, y = [], []
    for i in range(len(data) - window_size - forecast_horizon + 1):
        X.append(data[features].iloc[i:i + window_size].values)
        y.append(data[target].iloc[i + window_size:i + window_size + forecast_horizon].values)
    return np.array(X), np.array(y)


def training_row_count(total_rows, window_size, forecast_horizon, train_fraction):
    total_sequences = max(total_rows - window_size - forecast_horizon + 1, 0)
    split = int(train_fraction * total_sequences)
    if split == 0:
        return total_sequences, 0, 0
    return total_sequences, split, split + window_size + forecast_horizon - 1


@st.cache_resource
def train_model(X_train, y_train, window_size, forecast_horizon):
    model = Sequential()
    model.add(Input(shape=(window_size, X_train.shape[2])))
    model.add(LSTM(64))
    model.add(Dense(forecast_horizon))
    model.compile(optimizer='adam', loss='mse')
    model.fit(X_train, y_train, epochs=100, batch_size=16, validation_split=0.1, verbose=0)
    return model


def render_figure(fig, download_label, file_name):
    st.pyplot(fig)
    buffer = io.BytesIO()
    fig.savefig(buffer, format='png', bbox_inches='tight')
    st.download_button(download_label, buffer.getvalue(), file_name, 'image/png')
    plt.close(fig)


sales_df = pd.read_csv(SALES_CSV, parse_dates=['Date'], index_col='Date').sort_index()
products_df = load_products()
today = business_today()

main_tab1, main_tab2 = st.tabs(["📦 Inventory Management", "📈 Demand Forecasting"])

# ---------------------- TAB 1: Inventory Management ----------------------
with main_tab1:
    tab1, tab2, tab3, tab4 = st.tabs(["🧾 Billing", "📦 Product Details",
                                      "📊 Valuation & Summary", "⏳ Aging Report"])

    # ---------------------- TAB 1: Billing ----------------------
    with tab1:
        st.header("Inventory Management - Billing Form")

        billing_message = st.session_state.pop('billing_message', None)
        if billing_message:
            st.success(billing_message)

        col1, col2 = st.columns(2)
        with col1:
            category = st.selectbox("Product Category", products_df['CategoryName'].dropna().unique())
            filtered_products = products_df[products_df['CategoryName'] == category]
            product_name = st.selectbox("Product", filtered_products['ProductName'].unique())

        selected_product = filtered_products[filtered_products['ProductName'] == product_name].iloc[0]
        available_quantity = int(selected_product['Quantity'])
        catalogue_price = float(selected_product['ProductPrice'])

        with col2:
            st.metric("Available Stock", f"{available_quantity} units")
            st.caption(f"Catalogue price: {catalogue_price:.2f}")

        if selected_product['IsExpired']:
            st.warning("This product is past its expiry date and should not be sold.")

        if available_quantity < 1:
            st.error("This product is out of stock and cannot be billed.")
        else:
            with st.form("billing_form"):
                form_col1, form_col2 = st.columns(2)
                with form_col1:
                    quantity = st.number_input("Quantity", min_value=1, max_value=available_quantity, value=1)
                with form_col2:
                    price_per_unit = st.number_input("Price per Unit", min_value=0.0, value=catalogue_price)
                    sale_date = st.date_input("Date of Sale")

                submitted = st.form_submit_button("Submit Sale")

            if submitted:
                success, message = record_sale(selected_product['ProductID'], int(quantity),
                                               float(price_per_unit), sale_date)
                if success:
                    st.session_state['billing_message'] = message
                    st.rerun()
                else:
                    st.error(message)

    # ---------------------- TAB 2: Product Details ----------------------
    with tab2:
        st.header("Product & Category Details")
        category_filter = st.selectbox("Filter by Category",
                                       ["All"] + list(products_df['CategoryName'].dropna().unique()))

        if category_filter == "All":
            filtered_df = products_df
        else:
            filtered_df = products_df[products_df['CategoryName'] == category_filter]

        st.dataframe(filtered_df[['ProductName', 'CategoryName', 'Quantity', 'ProductPrice',
                                  'ProductExpiry', 'IsExpired']])

    # ---------------------- TAB 3: Valuation & Summary ----------------------
    with tab3:
        st.header("Inventory Valuation & Category-wise Summary")

        sellable_df = products_df[~products_df['IsExpired']]
        expired_value_df = products_df[products_df['IsExpired']]

        value_col1, value_col2 = st.columns(2)
        value_col1.metric("Sellable Inventory Value", f"{sellable_df['TotalValue'].sum():,.2f}")
        value_col2.metric("Expired Inventory Value", f"{expired_value_df['TotalValue'].sum():,.2f}")

        st.subheader("Detailed Inventory Valuation")
        st.dataframe(products_df[['ProductName', 'CategoryName', 'Quantity', 'ProductPrice',
                                  'TotalValue', 'IsExpired']])

        st.subheader("Category-wise Summary (Sellable Stock Only)")
        category_summary = sellable_df.groupby('CategoryName').agg(
            {'Quantity': 'sum', 'TotalValue': 'sum'}).reset_index()
        st.dataframe(category_summary)

        csv = products_df[['ProductID', 'ProductName', 'CategoryName', 'Quantity', 'ProductPrice',
                           'ProductExpiry', 'TotalValue', 'IsExpired']].to_csv(index=False)
        st.download_button(label="Download Inventory Data as CSV", data=csv,
                           file_name='inventory_data.csv', mime='text/csv')

    # ---------------------- TAB 4: Aging Report ----------------------
    with tab4:
        st.header("Inventory Aging Report")

        restock_message = st.session_state.pop('restock_message', None)
        if restock_message:
            st.success(restock_message)

        expiry_threshold = st.slider("Expiry Threshold (days)", min_value=1, max_value=365, value=30)
        low_stock_threshold = st.slider("Low Stock Threshold (units)", min_value=1, max_value=100, value=50)

        expired_mask, nearing_mask = classify_expiry(products_df, today, expiry_threshold)
        low_stock_mask = products_df['Quantity'] <= low_stock_threshold

        expired_df = products_df[expired_mask]
        nearing_expiry_df = products_df[nearing_mask]
        low_stock_df = products_df[low_stock_mask]
        restock_df = products_df[nearing_mask | low_stock_mask]

        st.subheader("Expired Products (Write-off Required)")
        st.dataframe(expired_df[['ProductName', 'CategoryName', 'ProductExpiry', 'Quantity', 'TotalValue']])

        st.subheader("Products Nearing Expiry")
        st.dataframe(nearing_expiry_df[['ProductName', 'CategoryName', 'ProductExpiry', 'Quantity']])

        st.subheader("Low Stock Products")
        st.dataframe(low_stock_df[['ProductName', 'CategoryName', 'Quantity']])

        st.subheader("Restock Recommended Products")
        st.dataframe(restock_df[['ProductName', 'CategoryName', 'ProductExpiry', 'Quantity']])

        restock_options = restock_df['ProductName'].tolist()
        selected_products = st.multiselect("Products to Restock", restock_options, default=restock_options)
        restock_quantity = st.number_input("Quantity to Add per Product", min_value=1, value=100)

        if st.button("Restock Now"):
            selected_ids = restock_df[restock_df['ProductName'].isin(selected_products)]['ProductID'].tolist()
            updated_count, message = record_restock(selected_ids, int(restock_quantity))
            if updated_count:
                st.session_state['restock_message'] = message
                st.rerun()
            else:
                st.warning(message)

        movements_df = read_stock_movements()
        if not movements_df.empty:
            st.subheader("Stock Movement Log")
            st.dataframe(movements_df.tail(50))
            st.download_button(label="Download Stock Movement Log", data=movements_df.to_csv(index=False),
                               file_name='stock_movements.csv', mime='text/csv')

# ---------------------- TAB 2: Demand Forecasting ----------------------
with main_tab2:
    st.header("Demand Forecasting")

    forecast_horizon = st.sidebar.slider('Select Forecast Horizon (months)', 1, 36, 6)
    category = st.sidebar.selectbox('Select Product Category', sales_df['Category'].unique())
    product_name = st.sidebar.selectbox('Select Product',
                                        sales_df[sales_df['Category'] == category]['ProductName'].unique())
    df_product = sales_df[(sales_df['Category'] == category)
                          & (sales_df['ProductName'] == product_name)].copy()

    df_product['Month'] = df_product.index.month
    df_product['Quarter'] = df_product.index.quarter
    df_product['Year'] = df_product.index.year
    df_product['Sales_Original'] = df_product['Sales']

    selected_year = st.sidebar.selectbox('Select Year for Seasonal Trend Analysis',
                                         sorted(df_product['Year'].unique()))

    total_sequences, split, train_rows = training_row_count(len(df_product), WINDOW_SIZE,
                                                            forecast_horizon, TRAIN_FRACTION)

    if split == 0 or split >= total_sequences:
        st.warning("Not enough data to train the model for this product.")
    else:
        scaler_sales = MinMaxScaler().fit(df_product[['Sales']].iloc[:train_rows])
        scaler_others = MinMaxScaler().fit(df_product[['Month', 'Quarter']].iloc[:train_rows])
        df_product['Sales'] = scaler_sales.transform(df_product[['Sales']])
        df_product[['Month', 'Quarter']] = scaler_others.transform(df_product[['Month', 'Quarter']])

        X, y = create_multivariate_sequences(df_product, FEATURES, TARGET, WINDOW_SIZE, forecast_horizon)
        X_train, X_test = X[:split], X[split:]
        y_train, y_test = y[:split], y[split:]

        model = train_model(X_train, y_train, WINDOW_SIZE, forecast_horizon)

        pred = model.predict(X_test)
        predicted = scaler_sales.inverse_transform(pred)
        actual = scaler_sales.inverse_transform(y_test)

        future_dates = pd.date_range(start=df_product.index[-1], periods=forecast_horizon + 1, freq='ME')[1:]
        future_pred = model.predict(np.array([df_product[FEATURES].iloc[-WINDOW_SIZE:].values]))
        future_sales = scaler_sales.inverse_transform(future_pred)[0]

        rmse = np.sqrt(mean_squared_error(actual.flatten(), predicted.flatten()))
        st.metric("RMSE", f"{rmse:.2f}")

        # Future Forecast
        st.subheader('Future Sales Forecast')
        fig, ax = plt.subplots(figsize=(12, 6))
        ax.plot(future_dates, future_sales, label='Predicted Sales')
        ax.set_title(f'Future Sales Forecast ({product_name})')
        ax.set_xlabel('Month')
        ax.set_ylabel('Sales')
        ax.tick_params(axis='x', rotation=45)
        ax.legend()
        ax.grid(True)
        render_figure(fig, "Download Future Sales Forecast Graph", "future_sales_forecast.png")

        forecast_df = pd.DataFrame({'Date': future_dates, 'Predicted Sales': future_sales})
        st.download_button(label="Download Forecast Data", data=forecast_df.to_csv(index=False),
                           file_name=f'forecast_{product_name}.csv', mime='text/csv')

        # Historical Sales
        st.subheader('Historical Monthly Sales Trends')
        fig, ax = plt.subplots(figsize=(12, 6))
        ax.plot(df_product.index, df_product['Sales_Original'], label='Sales')
        ax.set_title(f'Historical Monthly Sales Trends ({product_name})')
        ax.set_xlabel('Month')
        ax.set_ylabel('Sales')
        ax.tick_params(axis='x', rotation=45)
        ax.legend()
        ax.grid(True)
        render_figure(fig, "Download Historical Sales Trends Graph", "historical_sales_trends.png")

        # Seasonal Trends
        df_year = df_product[df_product['Year'] == selected_year]

        st.subheader(f'Monthly Sales Pattern - {selected_year}')
        monthly_avg = df_year.groupby(df_year.index.month)['Sales_Original'].mean().reindex(range(1, 13))
        monthly_avg.index = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun',
                             'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
        fig, ax = plt.subplots(figsize=(12, 6))
        monthly_avg.plot(kind='bar', color='skyblue', ax=ax)
        ax.set_title(f'Sales by Month ({product_name} - {selected_year})')
        ax.set_xlabel('Month')
        ax.set_ylabel('Sales')
        render_figure(fig, "Download Monthly Sales Pattern Graph", "seasonal_patterns_month.png")

        st.subheader(f'Quarterly Sales Pattern - {selected_year}')
        quarterly_avg = df_year.groupby(df_year.index.quarter)['Sales_Original'].mean().reindex([1, 2, 3, 4])
        fig, ax = plt.subplots(figsize=(12, 6))
        quarterly_avg.plot(kind='bar', color='skyblue', ax=ax)
        ax.set_title(f'Average Sales by Quarter ({product_name} - {selected_year})')
        ax.set_xlabel('Quarter')
        ax.set_ylabel('Average Sales')
        render_figure(fig, "Download Quarterly Sales Pattern Graph", "seasonal_patterns_quarter.png")

        # Product Comparison Graph
        st.subheader('Product Comparison in Category')
        fig, ax = plt.subplots(figsize=(12, 6))
        for product in sales_df[sales_df['Category'] == category]['ProductName'].unique():
            df_product_compare = sales_df[(sales_df['Category'] == category)
                                          & (sales_df['ProductName'] == product)]
            ax.plot(df_product_compare.index, df_product_compare['Sales'], label=product, alpha=0.5)
        ax.plot(df_product.index, df_product['Sales_Original'], label=f'{product_name} (Selected)',
                color='black', linewidth=2)
        ax.set_title(f'Monthly Sales Trends Comparison in {category} Category')
        ax.set_xlabel('Month')
        ax.set_ylabel('Sales')
        ax.tick_params(axis='x', rotation=45)
        ax.legend()
        ax.grid(True)
        render_figure(fig, "Download Product Comparison Graph", "product_comparison.png")
