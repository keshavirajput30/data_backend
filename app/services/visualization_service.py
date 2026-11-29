import numpy as np
import pandas as pd
from typing import Dict, Any, List, Optional
from app.services.dataset_service import dataset_service
from app.utils.data_types import sanitize_dict, sanitize_value

class VisualizationService:
    @staticmethod
    def generate_chart_data(dataset_id: str, config: Dict[str, Any]) -> Dict[str, Any]:
        session = dataset_service.get_session_or_404(dataset_id)
        df = session.active_df.copy()
        
        chart_type = config.get("chart_type", "bar")
        x_col = config.get("x_column")
        y_col = config.get("y_column")
        group_col = config.get("group_column")
        color_col = config.get("color_column")
        size_col = config.get("size_column")
        agg = config.get("aggregation", "count").lower()
        bins = int(config.get("bins", 20))
        title = config.get("title") or f"{chart_type.title()} Chart"

        # Apply optional filter
        filter_col = config.get("filter_column")
        filter_vals = config.get("filter_values")
        if filter_col and filter_vals and filter_col in df.columns:
            df = df[df[filter_col].isin(filter_vals)]

        result_data: List[Dict[str, Any]] = []
        meta: Dict[str, Any] = {"x": x_col, "y": y_col, "chart_type": chart_type}

        # 1. Histogram / Density
        if chart_type in ["histogram", "density"]:
            col = x_col or y_col
            if not col or col not in df.columns:
                raise ValueError("Histogram/Density requires a valid numerical column for x_column.")
            s = pd.to_numeric(df[col], errors="coerce").dropna()
            if len(s) == 0:
                return {"chart_type": chart_type, "title": title, "data": [], "meta": meta}
            
            counts, bin_edges = np.histogram(s, bins=bins)
            for i in range(len(counts)):
                start = float(bin_edges[i])
                end = float(bin_edges[i+1])
                mid = (start + end) / 2
                result_data.append({
                    "bin_start": round(start, 2),
                    "bin_end": round(end, 2),
                    "mid": round(mid, 2),
                    "label": f"{round(start, 1)} - {round(end, 1)}",
                    "count": int(counts[i]),
                    "density": round(float(counts[i]) / (len(s) * (end - start + 1e-9)), 5)
                })

        # 2. Scatter / Bubble
        elif chart_type in ["scatter", "bubble"]:
            if not x_col or not y_col or x_col not in df.columns or y_col not in df.columns:
                raise ValueError("Scatter/Bubble charts require valid x_column and y_column.")
            
            cols_to_pull = [x_col, y_col]
            if color_col and color_col in df.columns:
                cols_to_pull.append(color_col)
            if size_col and size_col in df.columns:
                cols_to_pull.append(size_col)
            
            sub_df = df[cols_to_pull].dropna().head(1000)
            for _, row in sub_df.iterrows():
                item = {
                    "x": sanitize_value(row[x_col]),
                    "y": sanitize_value(row[y_col])
                }
                if color_col and color_col in row:
                    item["group"] = str(row[color_col])
                if size_col and size_col in row:
                    item["size"] = sanitize_value(row[size_col])
                result_data.append(item)

        # 3. Bar / Grouped Bar / Stacked Bar
        elif chart_type in ["bar", "grouped_bar", "stacked_bar"]:
            if not x_col or x_col not in df.columns:
                raise ValueError("Bar charts require an x_column.")
            
            if group_col and group_col in df.columns:
                # Grouped/Stacked by two categorical dimensions
                if agg == "count" or not y_col or y_col not in df.columns:
                    grouped = df.groupby([x_col, group_col]).size().unstack(fill_value=0)
                else:
                    agg_fn = "mean" if agg == "mean" else ("sum" if agg == "sum" else ("median" if agg == "median" else "count"))
                    grouped = df.groupby([x_col, group_col])[y_col].agg(agg_fn).unstack(fill_value=0)
                
                meta["group_keys"] = [str(c) for c in grouped.columns]
                for idx, row in grouped.iterrows():
                    entry = {"name": str(idx)}
                    for g_col in grouped.columns:
                        entry[str(g_col)] = round(float(row[g_col]), 2)
                    result_data.append(entry)
            else:
                # Single categorical dimension
                if agg == "count" or not y_col or y_col not in df.columns:
                    vc = df[x_col].value_counts().head(25)
                    for k, v in vc.items():
                        result_data.append({"name": str(k), "value": int(v)})
                else:
                    s_y = pd.to_numeric(df[y_col], errors="coerce")
                    tmp_df = pd.DataFrame({"x": df[x_col], "y": s_y}).dropna()
                    if agg == "mean":
                        res = tmp_df.groupby("x")["y"].mean().head(25)
                    elif agg == "sum":
                        res = tmp_df.groupby("x")["y"].sum().head(25)
                    elif agg == "median":
                        res = tmp_df.groupby("x")["y"].median().head(25)
                    elif agg == "min":
                        res = tmp_df.groupby("x")["y"].min().head(25)
                    elif agg == "max":
                        res = tmp_df.groupby("x")["y"].max().head(25)
                    else:
                        res = tmp_df.groupby("x")["y"].count().head(25)
                    
                    for k, v in res.items():
                        result_data.append({"name": str(k), "value": round(float(v), 2)})

        # 4. Line / Area / Time-series
        elif chart_type in ["line", "area", "time_series"]:
            if not x_col or not y_col or x_col not in df.columns or y_col not in df.columns:
                raise ValueError("Line/Area charts require x_column and y_column.")
            
            s_y = pd.to_numeric(df[y_col], errors="coerce")
            tmp_df = pd.DataFrame({"x": df[x_col], "y": s_y}).dropna()
            
            # Aggregate if there are many duplicate X values
            if agg == "sum":
                aggregated = tmp_df.groupby("x", as_index=False)["y"].sum()
            elif agg == "mean":
                aggregated = tmp_df.groupby("x", as_index=False)["y"].mean()
            else:
                aggregated = tmp_df.head(200)
            
            for _, row in aggregated.iterrows():
                result_data.append({
                    "x": str(row["x"]),
                    "y": round(float(row["y"]), 2)
                })

        # 5. Pie / Donut
        elif chart_type in ["pie", "donut"]:
            col = x_col or y_col
            if not col or col not in df.columns:
                raise ValueError("Pie/Donut chart requires a column.")
            
            vc = df[col].value_counts().head(10)
            for k, v in vc.items():
                result_data.append({"name": str(k), "value": int(v)})

        # 6. Box Plot
        elif chart_type in ["box", "violin"]:
            if not y_col or y_col not in df.columns:
                raise ValueError("Box/Violin plot requires y_column (numerical).")
            
            s_y = pd.to_numeric(df[y_col], errors="coerce")
            
            if x_col and x_col in df.columns:
                tmp = pd.DataFrame({"group": df[x_col].astype(str), "val": s_y}).dropna()
                for grp, g_df in tmp.groupby("group"):
                    vals = g_df["val"]
                    if len(vals) > 0:
                        q1 = float(vals.quantile(0.25))
                        med = float(vals.median())
                        q3 = float(vals.quantile(0.75))
                        iqr = q3 - q1
                        result_data.append({
                            "group": str(grp),
                            "min": round(float(vals.min()), 2),
                            "q1": round(q1, 2),
                            "median": round(med, 2),
                            "q3": round(q3, 2),
                            "max": round(float(vals.max()), 2),
                            "lower_whisker": round(max(float(vals.min()), q1 - 1.5 * iqr), 2),
                            "upper_whisker": round(min(float(vals.max()), q3 + 1.5 * iqr), 2),
                            "count": len(vals)
                        })
            else:
                vals = s_y.dropna()
                q1 = float(vals.quantile(0.25))
                med = float(vals.median())
                q3 = float(vals.quantile(0.75))
                iqr = q3 - q1
                result_data.append({
                    "group": y_col,
                    "min": round(float(vals.min()), 2),
                    "q1": round(q1, 2),
                    "median": round(med, 2),
                    "q3": round(q3, 2),
                    "max": round(float(vals.max()), 2),
                    "lower_whisker": round(max(float(vals.min()), q1 - 1.5 * iqr), 2),
                    "upper_whisker": round(min(float(vals.max()), q3 + 1.5 * iqr), 2),
                    "count": len(vals)
                })

        return {
            "chart_type": chart_type,
            "title": title,
            "data": result_data,
            "meta": meta
        }

visualization_service = VisualizationService()
