import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
import streamlit as st
from datetime import datetime, timedelta

# Load data
df = pd.read_csv('sales_with_products.csv', parse_dates=['Date'], index_col='Date')
df = df.sort_index()

# Cache the model to avoid retraining on every run
@st.cache_resource
def train_model(X_train, y_train, window_size, forecast_horizon):
    model = Sequential()
    model.add(LSTM(64, input_shape=(window_size, X_train.shape[2])))
    model.add(Dense(forecast_horizon))
    model.compile(optimizer='adam', loss='mse')
    model.fit(X_train, y_train, epochs=100, batch_size=16, validation_split=0.1, verbose=0)
    return model

# Create tabs
main_tab1, main_tab2 = st.tabs(["📦 Inventory Management", "📈 Demand Forecasting"])

# ---------------------- TAB 1: Inventory Management ----------------------
# Load datasets
categories_df = pd.read_csv('categories_dataset.csv')
products_df = pd.read_csv('products_dataset.csv')

# Merge category names into products dataframe
products_df = products_df.merge(categories_df, on='CategoryID', how='left')
with main_tab1:
# Create tabs
    tab1, tab2, tab3, tab4 = st.tabs(["🧾 Billing", "📦 Product Details", "📊 Valuation & Summary", "⏳ Aging Report"]) 

    # ---------------------- TAB 1: Billing ----------------------
    with tab1:
        st.header("Inventory Management - Billing Form")    

        with st.form("billing_form"):
            col1, col2 = st.columns(2)
            with col1:
                category = st.selectbox("Product Category", products_df['CategoryName'].unique())
                filtered_products = products_df[products_df['CategoryName'] == category]
                product_name = st.selectbox("Product", filtered_products['ProductName'].unique())
                quantity = st.number_input("Quantity", min_value=1, value=1)
            with col2:
                price_per_unit = st.number_input("Price per Unit", min_value=0.0, value=100.0)
                date = st.date_input("Date of Sale")    

            submitted = st.form_submit_button("Submit Sale")
            if submitted:
                total = quantity * price_per_unit
                st.success(f"Sale recorded: {quantity} x {product_name} at ₹{price_per_unit:.2f} each on {date}. Total: ₹{total:.2f}")  

    # ---------------------- TAB 2: Product Details ----------------------
    with tab2:
        st.header("Product & Category Details")
        category_filter = st.selectbox("Filter by Category", ["All"] + list(products_df['CategoryName'].unique()))
        
        if category_filter == "All":
            filtered_df = products_df
        else:
            filtered_df = products_df[products_df['CategoryName'] == category_filter]
        
        st.dataframe(filtered_df[['ProductName', 'CategoryName', 'Quantity', 'ProductPrice']])  

    # ---------------------- TAB 3: Valuation & Summary ----------------------
    with tab3:
        st.header("Inventory Valuation & Category-wise Summary")
        
        # Calculate total value for each product
        products_df['TotalValue'] = products_df['Quantity'] * products_df['ProductPrice']
        
        # Display detailed table
        st.subheader("Detailed Inventory Valuation")
        st.dataframe(products_df[['ProductName', 'CategoryName', 'Quantity', 'ProductPrice', 'TotalValue']])
        
        # Display category-wise summary
        st.subheader("Category-wise Summary")
        category_summary = products_df.groupby('CategoryName').agg({'Quantity': 'sum', 'TotalValue': 'sum'}).reset_index()
        st.dataframe(category_summary)
        
        # Export inventory data as CSV
        csv = products_df.to_csv(index=False)
        st.download_button(label="Download Inventory Data as CSV", data=csv, file_name='inventory_data.csv', mime='text/csv')   

    # ---------------------- TAB 4: Aging Report ----------------------
    with tab4:
        st.header("Inventory Aging Report")
        
        # Expiry threshold slider
        expiry_threshold = st.slider("Expiry Threshold (days)", min_value=1, max_value=365, value=30)
        expiry_date_limit = datetime.now() + timedelta(days=expiry_threshold)
        
        # Low stock threshold slider
        low_stock_threshold = st.slider("Low Stock Threshold (units)", min_value=1, max_value=100, value=50)
        
        # Filter products nearing expiry
        nearing_expiry_df = products_df[pd.to_datetime(products_df['ProductExpiry']) <= expiry_date_limit]
        
        # Filter products with low stock
        low_stock_df = products_df[products_df['Quantity'] <= low_stock_threshold]
        
        # Combine both conditions
        restock_df = products_df[(pd.to_datetime(products_df['ProductExpiry']) <= expiry_date_limit) | (products_df['Quantity'] <= low_stock_threshold)]
        
        st.subheader("Products Nearing Expiry")
        st.dataframe(nearing_expiry_df[['ProductName', 'CategoryName', 'ProductExpiry', 'Quantity']])
        
        st.subheader("Low Stock Products")
        st.dataframe(low_stock_df[['ProductName', 'CategoryName', 'Quantity']])
        
        st.subheader("Restock Recommended Products")
        st.dataframe(restock_df[['ProductName', 'CategoryName', 'ProductExpiry', 'Quantity']])
        
        # Restock quantity input
        restock_quantity = st.number_input("Restock Quantity", min_value=1, value=100)
        
        # Restock Now button
        if st.button("Restock Now"):
            restock_df['Quantity'] = restock_quantity
            st.success(f"Restocked {len(restock_df)} products to {restock_quantity} units each.")
            
            # Log restocked items to CSV
            restock_log = restock_df[['ProductID', 'ProductName', 'CategoryName', 'ProductExpiry', 'Quantity']]
            restock_log.to_csv('restocked_items.csv', index=False)
            st.download_button(label="Download Restocked Items Log", data=restock_log.to_csv(index=False), file_name='restocked_items.csv', mime='text/csv')

# ---------------------- TAB 2: Demand Forecasting ----------------------
with main_tab2:
    st.header("Demand Forecasting")

    # Sidebar controls
    forecast_horizon = st.sidebar.slider('Select Forecast Horizon (months)', 1, 36, 6)
    category = st.sidebar.selectbox('Select Product Category', df['Category'].unique())
    product_name = st.sidebar.selectbox('Select Product', df[df['Category'] == category]['ProductName'].unique())
    df_product = df[(df['Category'] == category) & (df['ProductName'] == product_name)].copy()

    # Add seasonal features
    df_product['Month'] = df_product.index.month
    df_product['Quarter'] = df_product.index.quarter
    df_product['Year'] = df_product.index.year
    df_product['Sales_Original'] = df_product['Sales']

    selected_year = st.sidebar.selectbox('Select Year for Seasonal Trend Analysis', sorted(df_product['Year'].unique()))

    # Normalize for modeling
    scaler_sales = MinMaxScaler()
    df_product['Sales'] = scaler_sales.fit_transform(df_product[['Sales']])
    scaler_others = MinMaxScaler()
    df_product[['Month', 'Quarter']] = scaler_others.fit_transform(df_product[['Month', 'Quarter']])

    # Sequence creation
    def create_multivariate_sequences(data, features, target, window_size, forecast_horizon):
        X, y = [], []
        for i in range(len(data) - window_size - forecast_horizon + 1):
            X.append(data[features].iloc[i:i+window_size].values)
            y.append(data[target].iloc[i+window_size:i+window_size+forecast_horizon].values)
        return np.array(X), np.array(y)

    features = ['Sales', 'Month', 'Quarter']
    target = 'Sales'
    window_size = 12
    X, y = create_multivariate_sequences(df_product, features, target, window_size, forecast_horizon)

    if len(X) > 0:
        split = int(0.8 * len(X))
        X_train, X_test = X[:split], X[split:]
        y_train, y_test = y[:split], y[split:]

        model = train_model(X_train, y_train, window_size, forecast_horizon)

        pred = model.predict(X_test)
        predicted = scaler_sales.inverse_transform(pred)
        actual = scaler_sales.inverse_transform(y_test)

        future_dates = pd.date_range(start=df_product.index[-1], periods=forecast_horizon+1, freq='M')[1:]
        future_pred = model.predict(np.array([df_product[features].iloc[-window_size:].values]))
        future_sales = scaler_sales.inverse_transform(future_pred)[0]

        # Calculate RMSE
        from sklearn.metrics import mean_squared_error
        rmse = np.sqrt(mean_squared_error(actual.flatten(), predicted.flatten()))
        st.metric("RMSE", f"{rmse:.2f}")

        # Future Forecast
        st.subheader('Future Sales Forecast')
        plt.figure(figsize=(12, 6))
        plt.plot(future_dates, future_sales, label='Predicted Sales')
        plt.title(f'Future Sales Forecast ({product_name})')
        plt.xlabel('Month')
        plt.ylabel('Sales')
        plt.xticks(rotation=45)
        plt.legend()
        plt.grid(True)
        plt.savefig("future_sales_forecast.png")
        st.pyplot(plt)

        with open("future_sales_forecast.png", "rb") as file:
            st.download_button("Download Future Sales Forecast Graph", file, "future_sales_forecast.png", "image/png")
        # Download button for forecasted data
        forecast_df = pd.DataFrame({'Date': future_dates, 'Predicted Sales': future_sales})
        csv = forecast_df.to_csv(index=False)
        st.download_button(label="Download Forecast Data", data=csv, file_name=f'forecast_{product_name}.csv', mime='text/csv')


        # Historical Sales
        st.subheader('Historical Monthly Sales Trends')
        plt.figure(figsize=(12, 6))
        plt.plot(df_product.index, df_product['Sales_Original'], label='Sales')
        plt.title(f'Historical Monthly Sales Trends ({product_name})')
        plt.xlabel('Month')
        plt.ylabel('Sales')
        plt.xticks(rotation=45)
        plt.legend()
        plt.grid(True)
        plt.savefig("historical_sales_trends.png")
        st.pyplot(plt)

        with open("historical_sales_trends.png", "rb") as file:
            st.download_button("Download Historical Sales Trends Graph", file, "historical_sales_trends.png", "image/png")

        # Seasonal Trends
        df_year = df_product[df_product['Year'] == selected_year]

        st.subheader(f'Seasonal Patterns by Month - {selected_year}')
        monthly_avg = df_year.groupby(df_year.index.month)['Sales_Original'].mean().reindex(range(1, 13))
        monthly_avg.index = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 
                             'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
        monthly_avg.plot(kind='bar', color='skyblue')
        plt.title(f'Average Sales by Month ({product_name} - {selected_year})')
        plt.xlabel('Month')
        plt.ylabel('Average Sales')
        plt.savefig("seasonal_patterns_month.png")
        st.pyplot(plt)

        with open("seasonal_patterns_month.png", "rb") as file:
            st.download_button("Download Seasonal Patterns by Month Graph", file, "seasonal_patterns_month.png", "image/png")


        st.subheader(f'Seasonal Patterns by Quarter - {selected_year}')
        quarterly_avg = df_year.groupby(df_year.index.quarter)['Sales_Original'].mean().reindex([1, 2, 3, 4])
        quarterly_avg.plot(kind='bar', color='skyblue')
        plt.title(f'Average Sales by Quarter ({product_name} - {selected_year})')
        plt.xlabel('Quarter')
        plt.ylabel('Average Sales')
        plt.savefig("seasonal_patterns_quarter.png")
        st.pyplot(plt)

        with open("seasonal_patterns_quarter.png", "rb") as file:
            st.download_button("Download Seasonal Patterns by Quarter Graph", file, "seasonal_patterns_quarter.png", "image/png")

        # Product Comparison Graph
        st.subheader('Product Comparison in Category')
        plt.figure(figsize=(12, 6))
        for product in df[df['Category'] == category]['ProductName'].unique():
            df_product_compare = df[(df['Category'] == category) & (df['ProductName'] == product)]
            plt.plot(df_product_compare.index, df_product_compare['Sales'], label=product, alpha=0.5)
        plt.plot(df_product.index, df_product['Sales_Original'], label=f'{product_name} (Selected)', color='black', linewidth=2)
        plt.title(f'Monthly Sales Trends Comparison in {category} Category')
        plt.xlabel('Month')
        plt.ylabel('Sales')
        plt.xticks(rotation=45)
        plt.legend()
        plt.grid(True)
        plt.savefig("product_comparison.png")
        st.pyplot(plt)

        with open("product_comparison.png", "rb") as file:
            st.download_button("Download Product Comparison Graph", file, "product_comparison.png", "image/png")

    else:
        st.warning("Not enough data to train the model for this product.")