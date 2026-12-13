// =====================================================================================
//  Power Query (M) - one block per query. In Power BI Desktop: Home > Transform data >
//  New Source > Blank Query > Advanced Editor, paste a block, then rename the query as
//  indicated in the "// Query name:" header.
// =====================================================================================

// ---------- Query name: MartsPath   (Parameter, Type Text, Required) ----------
// Current value e.g.:  C:\projects\Retail-Demand-Forecast\data\marts
//
// ---------- Query name: ApiBaseUrl  (Parameter, Type Text) ----------   e.g.  http://localhost:8000
// ---------- Query name: ApiKey      (Parameter, Type Text) ----------
// ---------- Query name: ForecastStartDate (Parameter, Type Date) ----- first day after the last data point

// ---------- Query name: fnLoadMart ----------
(tableName as text) as table =>
let
    Source   = Csv.Document(File.Contents(MartsPath & "\" & tableName & ".csv"),
                            [Delimiter = ",", Encoding = 65001, QuoteStyle = QuoteStyle.Csv]),
    Promoted = Table.PromoteHeaders(Source, [PromoteAllScalars = true])
in
    Promoted

// ---------- Query name: dim_date ----------
let
    Source = fnLoadMart("dim_date"),
    Typed  = Table.TransformColumnTypes(Source, {
        {"date_key", Int64.Type}, {"date", type date}, {"year", Int64.Type}, {"quarter", Int64.Type},
        {"month", Int64.Type}, {"month_name", type text}, {"week_of_year", Int64.Type},
        {"day_of_week", Int64.Type}, {"day_name", type text}, {"is_weekend", Int64.Type},
        {"is_holiday", Int64.Type}, {"holiday_name", type text}, {"is_snap_day", Int64.Type},
        {"is_store_closed", Int64.Type}, {"year_month", type text}}, "en-US")
in
    Typed

// ---------- Query name: fact_sales_daily ----------
let
    Source = fnLoadMart("fact_sales_daily"),
    Typed  = Table.TransformColumnTypes(Source, {
        {"date_key", Int64.Type}, {"units_sold", type number}, {"units_sold_clean", type number},
        {"avg_price", type number}, {"est_revenue", type number}, {"is_closed", Int64.Type}}, "en-US")
in
    Typed

// ---------- Query name: fact_forecast ----------
let
    Source = fnLoadMart("fact_forecast"),
    Typed  = Table.TransformColumnTypes(Source, {
        {"date_key", Int64.Type}, {"model_run_id", type text}, {"model_name", type text},
        {"is_serving_model", Int64.Type}, {"record_type", type text}, {"actual_units", type number},
        {"forecast_units", type number}, {"lower_units", type number}, {"upper_units", type number},
        {"abs_error", type number}, {"pct_error", type number}, {"signed_error", type number}}, "en-US")
in
    Typed

// ---------- Query name: fact_inventory_plan ----------
let
    Source = fnLoadMart("fact_inventory_plan"),
    Typed  = Table.TransformColumnTypes(Source, {
        {"date_key", Int64.Type}, {"model_run_id", type text}, {"forecast_units", type number},
        {"protection_days", Int64.Type}, {"mu_protection_units", type number},
        {"sigma_protection_units", type number}, {"rel_error_std", type number},
        {"lead_time_days", Int64.Type}, {"review_period_days", Int64.Type},
        {"service_level_assumed", type number}, {"unit_cost", type number},
        {"safety_stock_units", type number}, {"order_up_to_units", type number}}, "en-US")
in
    Typed

// ---------- Query name: fact_inventory_simulation ----------
let
    Source = fnLoadMart("fact_inventory_simulation"),
    Typed  = Table.TransformColumnTypes(Source, {
        {"date_key", Int64.Type}, {"policy", type text}, {"demand", type number}, {"sales", type number},
        {"lost_sales", type number}, {"on_hand_end", type number}, {"order_qty", type number},
        {"order_up_to", type number}}, "en-US")
in
    Typed

// ---------- Query name: kpi_inventory_policy ----------
let
    Source = fnLoadMart("kpi_inventory_policy"),
    Typed  = Table.TransformColumnTypes(Source, {
        {"policy", type text}, {"fill_rate_pct", type number}, {"stockout_days", Int64.Type},
        {"stockout_day_rate_pct", type number}, {"avg_on_hand_units", type number},
        {"holding_cost", type number}, {"lost_margin_cost", type number}, {"orders_placed", Int64.Type},
        {"ordering_cost", type number}, {"days", Int64.Type}, {"total_cost", type number}}, "en-US")
in
    Typed

// ---------- Query name: dim_model_metrics ----------
let
    Source = fnLoadMart("dim_model_metrics"),
    Typed  = Table.TransformColumnTypes(Source, {
        {"model_run_id", type text}, {"model_name", type text}, {"split", type text},
        {"is_serving_model", Int64.Type}, {"mae", type number}, {"rmse", type number},
        {"mape", type number}, {"smape", type number}, {"wape", type number},
        {"bias_pct", type number}, {"n", Int64.Type}}, "en-US")
in
    Typed

// ---------- Query name: feature_importance  (exists after `retail-forecast train`) ----------
let
    Source = fnLoadMart("feature_importance"),
    Typed  = Table.TransformColumnTypes(Source, {{"feature", type text}, {"importance", type number}}, "en-US")
in
    Typed

// ---------- Query name: LiveForecast  (optional: real-time call to the FastAPI service) ----------
// RelativePath + Query keeps the data source static so scheduled refresh works in the Power BI Service.
let
    Response = Web.Contents(ApiBaseUrl, [
        RelativePath = "v1/forecast",
        Query = [start_date = Date.ToText(ForecastStartDate, "yyyy-MM-dd"), horizon_days = "28", model = "auto"],
        Headers = [#"X-API-Key" = ApiKey]
    ]),
    Json      = Json.Document(Response),
    Rows      = Table.FromList(Json[forecasts], Splitter.SplitByNothing(), {"row"}),
    Expanded  = Table.ExpandRecordColumn(Rows, "row", {"date", "forecast", "lower", "upper", "store_closed", "snap_day", "holiday"}),
    Typed     = Table.TransformColumnTypes(Expanded, {
        {"date", type date}, {"forecast", type number}, {"lower", type number}, {"upper", type number},
        {"store_closed", type logical}, {"snap_day", type logical}, {"holiday", type text}}, "en-US")
in
    Typed
