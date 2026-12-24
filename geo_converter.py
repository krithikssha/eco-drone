import math

def pixel_to_gps(drone_lat, drone_lon, altitude_m, yaw_deg, pixel_x, pixel_y, frame_w=1920, frame_h=1080, fov_h_deg=82.0):
    """
    Converts a trash detection's (pixel_x, pixel_y) in a downward-facing drone frame
    into real-world (latitude, longitude) coordinates.
    """
    # 1. Calculate ground width & height visible to the camera (in meters)
    fov_h_rad = math.radians(fov_h_deg)
    ground_width_m = 2 * altitude_m * math.tan(fov_h_rad / 2)
    ground_height_m = ground_width_m * (frame_h / frame_w)

    # 2. Offset from center of the frame (-0.5 to +0.5)
    norm_x = (pixel_x - (frame_w / 2)) / frame_w
    norm_y = ((frame_h / 2) - pixel_y) / frame_h  # Inverted because y=0 is top of image

    # 3. Convert normalized offset to meters relative to the drone
    offset_right_m = norm_x * ground_width_m
    offset_forward_m = norm_y * ground_height_m

    # 4. Rotate offsets by drone's heading (yaw_deg: 0 = North, 90 = East)
    yaw_rad = math.radians(yaw_deg)
    east_m = offset_forward_m * math.sin(yaw_rad) + offset_right_m * math.cos(yaw_rad)
    north_m = offset_forward_m * math.cos(yaw_rad) - offset_right_m * math.sin(yaw_rad)

    # 5. Convert meters to Latitude / Longitude shifts
    earth_radius_m = 6378137.0
    delta_lat = (north_m / earth_radius_m) * (180 / math.pi)
    delta_lon = (east_m / (earth_radius_m * math.cos(math.radians(drone_lat)))) * (180 / math.pi)

    return round(drone_lat + delta_lat, 7), round(drone_lon + delta_lon, 7)


def haversine_distance_m(lat1, lon1, lat2, lon2):
    """Returns the distance in meters between two GPS coordinates."""
    R = 6371000.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)

    a = math.sin(dphi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2) ** 2
    return 2 * R * math.atan2(math.sqrt(a), math.sqrt(1 - a))


def is_duplicate_spot(new_lat, new_lon, existing_spots, threshold_m=3.0):
    """
    Checks if a newly detected waste spot is within `threshold_m` meters
    of an already recorded spot so we don't drop 50 pins on the same trash pile.
    """
    for spot in existing_spots:
        dist = haversine_distance_m(new_lat, new_lon, spot["lat"], spot["lon"])
        if dist <= threshold_m:
            return True
    return False


if __name__ == "__main__":
    # Quick test using Chennai coordinates
    drone_lat, drone_lon = 13.0827000, 80.2707000
    trash_lat, trash_lon = pixel_to_gps(
        drone_lat=drone_lat,
        drone_lon=drone_lon,
        altitude_m=30.0,
        yaw_deg=45.0,
        pixel_x=1400,
        pixel_y=300
    )
    print(f"Drone GPS: ({drone_lat}, {drone_lon})")
    print(f"Calculated Trash GPS: ({trash_lat}, {trash_lon})")

    existing = [{"lat": trash_lat, "lon": trash_lon}]
    print("Is nearby point duplicate?", is_duplicate_spot(trash_lat + 0.00001, trash_lon, existing))
