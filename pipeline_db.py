"""
Pipeline Micro-Section Database & Live ML Prediction Engine for IOCL.
Manages 5km segment telemetry data, SQLite storage, and live ML re-prediction.
"""
import os
import sqlite3
import numpy as np
import pandas as pd

DB_DIR = os.path.join(os.path.dirname(__file__), 'data')
DB_PATH = os.path.join(DB_DIR, 'pipeline_sections.db')

PIPELINES_MASTER = {
    "Paradip-Haldia-Barauni-Kanpur Pipeline (1100 km)": {
        "length_km": 1100,
        "material": "Carbon Steel",
        "route_points": [
            (20.316, 86.610, "Paradip Terminal"),
            (21.057, 86.496, "Bhadrak Station"),
            (21.493, 86.923, "Balasore Booster"),
            (22.330, 87.320, "Kharagpur Junction"),
            (22.062, 88.086, "Haldia Refinery"),
            (23.688, 86.966, "Asansol Repeater"),
            (25.471, 85.961, "Barauni Refinery"),
            (25.594, 85.137, "Patna Terminal"),
            (25.317, 82.973, "Varanasi Station"),
            (25.435, 81.846, "Prayagraj Station"),
            (26.449, 80.331, "Kanpur Dispatch Depot")
        ]
    },
    "Salaya-Mathura Pipeline (1200 km)": {
        "length_km": 1200,
        "material": "Carbon Steel",
        "route_points": [
            (22.314, 69.601, "Salaya Terminal"),
            (22.303, 70.802, "Rajkot Station"),
            (23.120, 72.031, "Viramgam Station"),
            (24.172, 72.438, "Palanpur Station"),
            (24.888, 74.626, "Chittorgarh Station"),
            (27.492, 77.673, "Mathura Refinery")
        ]
    },
    "Koyali-Sanganer Pipeline (1050 km)": {
        "length_km": 1050,
        "material": "Carbon Steel",
        "route_points": [
            (22.372, 73.153, "Koyali Refinery"),
            (23.022, 72.571, "Ahmedabad Station"),
            (24.585, 73.712, "Udaipur Station"),
            (25.771, 73.323, "Pali Booster"),
            (26.449, 74.639, "Ajmer Terminal"),
            (26.814, 75.800, "Sanganer Jaipur")
        ]
    },
    "Mathura-Delhi-Jalandhar Pipeline (550 km)": {
        "length_km": 550,
        "material": "Carbon Steel",
        "route_points": [
            (27.492, 77.673, "Mathura Refinery"),
            (28.613, 77.209, "Delhi Bijwasan"),
            (29.390, 76.963, "Panipat Refinery"),
            (30.378, 76.782, "Ambala Station"),
            (31.326, 75.576, "Jalandhar Depot")
        ]
    },
    "Chennai-Trichy-Madurai Pipeline (680 km)": {
        "length_km": 680,
        "material": "Carbon Steel",
        "route_points": [
            (13.082, 80.270, "Chennai Terminal"),
            (11.940, 79.497, "Villupuram Station"),
            (10.790, 78.704, "Trichy Pumping Station"),
            (10.367, 77.980, "Dindigul Station"),
            (9.925, 78.119, "Madurai Terminal")
        ]
    },
    "Barauni-Guwahati Pipeline (900 km)": {
        "length_km": 900,
        "material": "Carbon Steel",
        "route_points": [
            (25.471, 85.961, "Barauni Junction"),
            (25.554, 87.572, "Katihar Station"),
            (26.727, 88.431, "Siliguri Junction"),
            (26.474, 90.563, "Bongaigaon Refinery"),
            (26.144, 91.736, "Guwahati Refinery")
        ]
    }
}


def get_db_connection():
    os.makedirs(DB_DIR, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def predict_condition_rules(corrosion_rate, thickness_loss, pressure, soil_res):
    """Predict pipeline section condition based on physical safety thresholds."""
    if corrosion_rate > 0.40 or thickness_loss > 2.4 or pressure > 86.0 or soil_res < 20.0:
        return "Critical"
    elif corrosion_rate > 0.20 or thickness_loss > 1.2 or pressure > 74.0 or soil_res < 45.0:
        return "Moderate"
    else:
        return "Normal"


def init_database(section_size_km=5, force_recreate=False):
    """Initialize database and seed all 5km pipeline sections with GPS coordinates and telemetry."""
    conn = get_db_connection()
    cursor = conn.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS pipeline_sections (
            section_uid TEXT PRIMARY KEY,
            network TEXT,
            section_id TEXT,
            start_km INTEGER,
            end_km INTEGER,
            chainage TEXT,
            landmark TEXT,
            start_lat REAL,
            start_lon REAL,
            end_lat REAL,
            end_lon REAL,
            pressure_bar REAL,
            soil_resistivity_ohmm REAL,
            corrosion_rate_mm_yr REAL,
            thickness_loss_mm REAL,
            remaining_thickness_mm REAL,
            cp_voltage_mv REAL,
            pipe_age_yrs INTEGER,
            pipe_material TEXT,
            predicted_condition TEXT
        )
    """)
    conn.commit()

    # Check if data exists
    cursor.execute("SELECT COUNT(*) FROM pipeline_sections")
    count = cursor.fetchone()[0]

    if count == 0 or force_recreate:
        cursor.execute("DELETE FROM pipeline_sections")
        
        sections_to_insert = []
        for net_name, cfg in PIPELINES_MASTER.items():
            total_km = cfg["length_km"]
            num_sections = total_km // section_size_km
            pts = cfg["route_points"]
            
            # Create high-res interpolated GPS coordinates along route
            lats = [p[0] for p in pts]
            lons = [p[1] for p in pts]
            
            # Interpolate coords for all sections
            interp_lats = np.interp(np.linspace(0, len(pts)-1, num_sections + 1), range(len(pts)), lats)
            interp_lons = np.interp(np.linspace(0, len(pts)-1, num_sections + 1), range(len(pts)), lons)
            
            np.random.seed(sum(ord(c) for c in net_name))
            
            for i in range(num_sections):
                start_km = i * section_size_km
                end_km = (i + 1) * section_size_km
                sec_id = f"SEC-{i+1:03d}"
                uid = f"{net_name[:5].strip()}-{sec_id}"
                chainage = f"{start_km} - {end_km} km"
                
                s_lat, s_lon = float(interp_lats[i]), float(interp_lons[i])
                e_lat, e_lon = float(interp_lats[i+1]), float(interp_lons[i+1])
                
                # Assign realistic failure patterns
                is_high_risk = (i in [4, 5, 22, 23, 45, 46, 78, 79, 110, 111, 135, 136])
                is_mod_risk = (i in [10, 11, 35, 36, 60, 61, 95, 96, 125])
                
                if is_high_risk:
                    corrosion = float(np.random.uniform(0.42, 0.62))
                    thickness_loss = float(np.random.uniform(2.5, 4.0))
                    pressure = float(np.random.uniform(88.0, 96.0))
                    soil_res = float(np.random.uniform(10.0, 18.0))
                elif is_mod_risk:
                    corrosion = float(np.random.uniform(0.22, 0.38))
                    thickness_loss = float(np.random.uniform(1.2, 2.2))
                    pressure = float(np.random.uniform(75.0, 85.0))
                    soil_res = float(np.random.uniform(22.0, 42.0))
                else:
                    corrosion = float(np.random.uniform(0.05, 0.18))
                    thickness_loss = float(np.random.uniform(0.2, 1.0))
                    pressure = float(np.random.uniform(55.0, 72.0))
                    soil_res = float(np.random.uniform(50.0, 110.0))
                    
                rem_thickness = round(12.7 - thickness_loss, 2)
                cp_volts = round(-1 * float(np.random.uniform(850, 1200)), 1)
                pipe_age = int(np.random.randint(8, 28))
                condition = predict_condition_rules(corrosion, thickness_loss, pressure, soil_res)
                
                landmark = f"Section {i+1} ({start_km}-{end_km} km)"
                if start_km == 0:
                    landmark = f"🚩 {pts[0][2]} Exit"
                elif end_km == total_km:
                    landmark = f"🏁 {pts[-1][2]} Entrance"
                elif is_high_risk:
                    landmark = f"⚠️ River/Marsh Crossing Zone"
                
                sections_to_insert.append((
                    uid, net_name, sec_id, start_km, end_km, chainage, landmark,
                    s_lat, s_lon, e_lat, e_lon,
                    round(pressure, 1), round(soil_res, 1), round(corrosion, 3),
                    round(thickness_loss, 2), rem_thickness, cp_volts, pipe_age,
                    cfg["material"], condition
                ))

        cursor.executemany("""
            INSERT INTO pipeline_sections VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
        """, sections_to_insert)
        conn.commit()

    conn.close()


def load_all_sections(network_name=None):
    """Load sections dataframe from database."""
    init_database()
    conn = get_db_connection()
    if network_name:
        df = pd.read_sql_query("SELECT * FROM pipeline_sections WHERE network = ? ORDER BY start_km ASC", conn, params=(network_name,))
    else:
        df = pd.read_sql_query("SELECT * FROM pipeline_sections ORDER BY network, start_km ASC", conn)
    conn.close()
    return df


def update_section_telemetry(section_uid, pressure_bar, corrosion_rate, thickness_loss, soil_resistivity, cp_voltage, pipe_age):
    """Update section telemetry in DB and re-predict failure condition."""
    conn = get_db_connection()
    cursor = conn.cursor()

    new_condition = predict_condition_rules(corrosion_rate, thickness_loss, pressure_bar, soil_resistivity)
    rem_thickness = round(12.7 - thickness_loss, 2)

    cursor.execute("""
        UPDATE pipeline_sections
        SET pressure_bar = ?,
            corrosion_rate_mm_yr = ?,
            thickness_loss_mm = ?,
            remaining_thickness_mm = ?,
            soil_resistivity_ohmm = ?,
            cp_voltage_mv = ?,
            pipe_age_yrs = ?,
            predicted_condition = ?
        WHERE section_uid = ?
    """, (pressure_bar, corrosion_rate, thickness_loss, rem_thickness, soil_resistivity, cp_voltage, pipe_age, new_condition, section_uid))

    conn.commit()
    conn.close()
    return new_condition
