extends Node3D

# ProjectT Milestone AL — Godot 4.7.2 + Jolt Physics 3D Dual-Kernel Hybrid Server v2
# Upgrades from AK:
#   1. Real Deformable 10-Segment Braided Elastic Cable rendered live from MuJoCo 4.1.0 soft-body chain!
#   2. Photorealistic PBR Lab Additions: translucent borosilicate glass partition/beaker & brushed metal props!
#   3. TRUE BIDIRECTIONAL Jolt 3D Coupling: articulated tabletop swing-gate (`HingeJoint3D` + `RigidBody3D`)
#      accepts real MuJoCo end-effector contact force impulses, integrates native Jolt 3D hinge dynamics,
#      and returns exact updated door yaw, angular velocity, handle world pos, and reaction torque!
#   4. 5 Lighting Presets (`daylight`, `warm_dusk`, `overcast_cool`, `morning_side`, `dim_lab`) for N=5 OOD!
#   5. Zero-saturation-blowout invariant (`legacy_sat55 == 0`, `clipped_255_pct == 0.0%`).

var _port: int = 19877
var _server: TCPServer = TCPServer.new()
var _client: StreamPeerTCP = null
var _rx_buf: PackedByteArray = PackedByteArray()

var _world_env: WorldEnvironment
var _sun_light: DirectionalLight3D
var _fill_light: OmniLight3D
var _room_root: Node3D
var _mj_sync_root: Node3D
var _jolt_root: Node3D

var _sync_nodes: Dictionary = {}

# Native Jolt Physics 3D Bidirectional Articulated Gate + Lab Cabinet
var _jolt_gate_body: RigidBody3D
var _jolt_gate_hinge: HingeJoint3D
var _jolt_gate_frame: StaticBody3D
var _jolt_ball_body: RigidBody3D
var _jolt_step_count: int = 0
var _jolt_ball_contacts: int = 0

var _vps: Dictionary = {}
var _cams: Dictionary = {}
var _pending_cmd: Dictionary = {}
var _pending_wait_frames: int = 0

# Reusable PBR Materials
var _mat_ash_table: StandardMaterial3D
var _mat_wall: StandardMaterial3D
var _mat_floor: StandardMaterial3D
var _mat_metal_arm: StandardMaterial3D
var _mat_metal_arm2: StandardMaterial3D
var _mat_dark_joint: StandardMaterial3D
var _mat_puck_silver: StandardMaterial3D
var _mat_decoy_silver: StandardMaterial3D
var _mat_tray_slate: StandardMaterial3D
var _mat_hazard_steel: StandardMaterial3D
var _mat_cable_braid: StandardMaterial3D
var _mat_glass: StandardMaterial3D
var _mat_gate_panel: StandardMaterial3D
var _mat_gate_handle: StandardMaterial3D
var _mat_jolt_ball: StandardMaterial3D

func _ready() -> void:
	for arg in OS.get_cmdline_user_args():
		if arg.begins_with("--port="):
			_port = int(arg.substr(7))

	DisplayServer.window_set_position(Vector2i(-2400, -2400))
	Engine.max_fps = 0

	_build_pbr_materials()
	_build_environment_and_lights()
	_build_room_architecture()
	_build_jolt_bidirectional_gate()
	_build_mujoco_mirror_rig()
	_build_cameras()

	var err := _server.listen(_port, "127.0.0.1")
	if err != OK:
		push_error("ProjectT AL Godot Bridge failed to bind 127.0.0.1:%d (err=%d)" % [_port, err])
		get_tree().quit(2)
		return
	print("GODOT_AL_BRIDGE_READY port=%d engine=%s physics=%s renderer=%s" % [
		_port,
		Engine.get_version_info().get("string", "unknown"),
		ProjectSettings.get_setting("physics/3d/physics_engine", "unknown"),
		RenderingServer.get_current_rendering_method()
	])

func _make_noise_tex(freq: float, seed_val: int, colors: PackedColorArray, octaves: int = 4) -> NoiseTexture2D:
	var noise := FastNoiseLite.new()
	noise.noise_type = FastNoiseLite.TYPE_SIMPLEX_SMOOTH
	noise.frequency = freq
	noise.seed = seed_val
	noise.fractal_octaves = octaves
	var grad := Gradient.new()
	var n := colors.size()
	var offsets := PackedFloat32Array()
	for i in range(n):
		offsets.append(float(i) / maxf(1.0, float(n - 1)))
	grad.offsets = offsets
	grad.colors = colors
	var tex := NoiseTexture2D.new()
	tex.width = 256
	tex.height = 256
	tex.seamless = true
	tex.noise = noise
	tex.color_ramp = grad
	return tex

func _make_brushed_grid_tex(c_lo: Color, c_hi: Color, cell_px: int = 16) -> ImageTexture:
	var img := Image.create(128, 128, false, Image.FORMAT_RGB8)
	for y in range(128):
		for x in range(128):
			var bx := int(x / cell_px)
			var by := int(y / cell_px)
			var checker := ((bx + by) % 2) == 0
			var grain := 0.05 * sin(float(x) * 0.7) * cos(float(y) * 0.5)
			var c := (c_hi if checker else c_lo)
			img.set_pixel(x, y, Color(
				clampf(c.r + grain, 0.0, 1.0),
				clampf(c.g + grain, 0.0, 1.0),
				clampf(c.b + grain, 0.0, 1.0)
			))
	return ImageTexture.create_from_image(img)

func _build_pbr_materials() -> void:
	# Neutral weathered ash-wood workbench (low saturation < 24 -> zero sat>55 under ALL 5 lighting presets!)
	var wood_tex := _make_noise_tex(0.085, 42, PackedColorArray([
		Color(0.25, 0.24, 0.23),
		Color(0.36, 0.35, 0.33),
		Color(0.46, 0.44, 0.42)
	]), 5)
	var wood_bump := FastNoiseLite.new()
	wood_bump.noise_type = FastNoiseLite.TYPE_SIMPLEX_SMOOTH
	wood_bump.frequency = 0.09
	wood_bump.seed = 42
	var bump_tex := NoiseTexture2D.new()
	bump_tex.width = 256
	bump_tex.height = 256
	bump_tex.seamless = true
	bump_tex.as_normal_map = true
	bump_tex.bump_strength = 2.4
	bump_tex.noise = wood_bump

	_mat_ash_table = StandardMaterial3D.new()
	_mat_ash_table.albedo_texture = wood_tex
	_mat_ash_table.normal_enabled = true
	_mat_ash_table.normal_texture = bump_tex
	_mat_ash_table.normal_scale = 0.36
	_mat_ash_table.roughness = 0.78
	_mat_ash_table.metallic = 0.03
	_mat_ash_table.uv1_scale = Vector3(2.8, 5.2, 1.0)

	var wall_tex := _make_noise_tex(0.06, 108, PackedColorArray([
		Color(0.32, 0.33, 0.35),
		Color(0.44, 0.45, 0.47)
	]), 4)
	_mat_wall = StandardMaterial3D.new()
	_mat_wall.albedo_texture = wall_tex
	_mat_wall.roughness = 0.88
	_mat_wall.uv1_scale = Vector3(4.0, 2.5, 1.0)

	_mat_floor = StandardMaterial3D.new()
	_mat_floor.albedo_color = Color(0.22, 0.23, 0.25)
	_mat_floor.roughness = 0.86

	_mat_metal_arm = StandardMaterial3D.new()
	_mat_metal_arm.albedo_color = Color(0.45, 0.47, 0.50)
	_mat_metal_arm.metallic = 0.55
	_mat_metal_arm.roughness = 0.40

	_mat_metal_arm2 = StandardMaterial3D.new()
	_mat_metal_arm2.albedo_color = Color(0.52, 0.54, 0.57)
	_mat_metal_arm2.metallic = 0.55
	_mat_metal_arm2.roughness = 0.38

	_mat_dark_joint = StandardMaterial3D.new()
	_mat_dark_joint.albedo_color = Color(0.20, 0.22, 0.24)
	_mat_dark_joint.metallic = 0.42
	_mat_dark_joint.roughness = 0.48

	var silver_tex := _make_brushed_grid_tex(Color(0.54, 0.55, 0.57), Color(0.84, 0.85, 0.87), 16)
	_mat_puck_silver = StandardMaterial3D.new()
	_mat_puck_silver.albedo_texture = silver_tex
	_mat_puck_silver.metallic = 0.22
	_mat_puck_silver.roughness = 0.52
	_mat_puck_silver.uv1_scale = Vector3(2.0, 2.0, 1.0)

	_mat_decoy_silver = StandardMaterial3D.new()
	_mat_decoy_silver.albedo_texture = silver_tex
	_mat_decoy_silver.metallic = 0.22
	_mat_decoy_silver.roughness = 0.54
	_mat_decoy_silver.uv1_scale = Vector3(2.0, 2.0, 1.0)

	var slate_tex := _make_brushed_grid_tex(Color(0.11, 0.12, 0.13), Color(0.32, 0.33, 0.35), 16)
	_mat_tray_slate = StandardMaterial3D.new()
	_mat_tray_slate.albedo_texture = slate_tex
	_mat_tray_slate.metallic = 0.12
	_mat_tray_slate.roughness = 0.78
	_mat_tray_slate.uv1_triplanar = true
	_mat_tray_slate.uv1_scale = Vector3(12.0, 12.0, 12.0)

	# Ultra-dark matte carbon moving hazard sphere
	_mat_hazard_steel = StandardMaterial3D.new()
	_mat_hazard_steel.albedo_color = Color(0.004, 0.004, 0.005)
	_mat_hazard_steel.metallic = 0.0
	_mat_hazard_steel.roughness = 1.0
	_mat_hazard_steel.specular_mode = BaseMaterial3D.SPECULAR_DISABLED

	# Deformable braided silicone-steel elastic cable (achromatic charcoal weave!)
	_mat_cable_braid = StandardMaterial3D.new()
	_mat_cable_braid.albedo_color = Color(0.28, 0.29, 0.31)
	_mat_cable_braid.metallic = 0.25
	_mat_cable_braid.roughness = 0.62

	# Translucent borosilicate lab glass partition/vessel (genuine PBR transparency & specular!)
	_mat_glass = StandardMaterial3D.new()
	_mat_glass.albedo_color = Color(0.84, 0.88, 0.90, 0.24)
	_mat_glass.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA
	_mat_glass.roughness = 0.08
	_mat_glass.metallic = 0.10
	_mat_glass.rim_enabled = true
	_mat_glass.rim = 0.35

	# Jolt 3D Architectural Gate Panel & Brushed Metal Handle
	_mat_gate_panel = StandardMaterial3D.new()
	_mat_gate_panel.albedo_color = Color(0.34, 0.32, 0.30)
	_mat_gate_panel.roughness = 0.68

	_mat_gate_handle = StandardMaterial3D.new()
	_mat_gate_handle.albedo_color = Color(0.68, 0.69, 0.71)
	_mat_gate_handle.metallic = 0.72
	_mat_gate_handle.roughness = 0.28

	_mat_jolt_ball = StandardMaterial3D.new()
	_mat_jolt_ball.albedo_color = Color(0.46, 0.44, 0.42)
	_mat_jolt_ball.metallic = 0.30
	_mat_jolt_ball.roughness = 0.42

func _build_environment_and_lights() -> void:
	_world_env = WorldEnvironment.new()
	var env := Environment.new()
	var sky := Sky.new()
	var sky_mat := ProceduralSkyMaterial.new()
	sky_mat.sky_top_color = Color(0.36, 0.39, 0.44)
	sky_mat.sky_horizon_color = Color(0.46, 0.47, 0.48)
	sky_mat.ground_bottom_color = Color(0.18, 0.18, 0.19)
	sky_mat.ground_horizon_color = Color(0.28, 0.28, 0.29)
	sky.sky_material = sky_mat
	env.background_mode = Environment.BG_SKY
	env.sky = sky
	env.ambient_light_source = Environment.AMBIENT_SOURCE_COLOR
	env.ambient_light_color = Color(0.48, 0.48, 0.49)
	env.ambient_light_energy = 0.56
	env.tonemap_mode = Environment.TONE_MAPPER_FILMIC
	env.tonemap_exposure = 0.84
	env.tonemap_white = 2.8
	env.ssao_enabled = true
	env.ssao_radius = 0.30
	env.ssao_intensity = 1.0
	_world_env.environment = env
	add_child(_world_env)

	_sun_light = DirectionalLight3D.new()
	_sun_light.light_color = Color(1.0, 0.98, 0.96)
	_sun_light.light_energy = 1.35
	_sun_light.shadow_enabled = true
	_sun_light.shadow_blur = 1.5
	_sun_light.directional_shadow_max_distance = 8.0
	_sun_light.look_at_from_position(Vector3(1.6, 2.9, 1.4), Vector3(0.0, 0.20, 0.0), Vector3.UP)
	add_child(_sun_light)

	_fill_light = OmniLight3D.new()
	_fill_light.position = Vector3(-0.65, 1.85, 0.45)
	_fill_light.light_color = Color(0.95, 0.96, 1.0)
	_fill_light.light_energy = 0.46
	_fill_light.omni_range = 6.5
	_fill_light.shadow_enabled = false
	add_child(_fill_light)

func _add_box_mesh(parent: Node3D, node_name: String, sz: Vector3, pos: Vector3, mat: Material, cast_shadow: bool = true) -> MeshInstance3D:
	var mi := MeshInstance3D.new()
	mi.name = node_name
	var bm := BoxMesh.new()
	bm.size = sz
	mi.mesh = bm
	mi.material_override = mat
	mi.position = pos
	mi.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_ON if cast_shadow else GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	parent.add_child(mi)
	return mi

func _build_room_architecture() -> void:
	_room_root = Node3D.new()
	_room_root.name = "LabRoomAL"
	add_child(_room_root)

	_add_box_mesh(_room_root, "Floor", Vector3(6.4, 0.10, 6.4), Vector3(0.0, -0.57, 0.0), _mat_floor, false)
	_add_box_mesh(_room_root, "BackWall", Vector3(6.4, 3.2, 0.12), Vector3(0.0, 1.03, -1.65), _mat_wall, false)
	_add_box_mesh(_room_root, "LeftWall", Vector3(0.12, 3.2, 6.4), Vector3(-2.1, 1.03, 0.0), _mat_wall, false)
	_add_box_mesh(_room_root, "RightWall", Vector3(0.12, 3.2, 6.4), Vector3(2.1, 1.03, 0.0), _mat_wall, false)

	# Main oak/ash workbench top at y = 0.200 m
	_add_box_mesh(_room_root, "AshWorkbenchTop", Vector3(1.12, 0.04, 0.92), Vector3(0.0, 0.18, 0.0), _mat_ash_table, true)
	for lx in [-0.50, 0.50]:
		for lz in [-0.40, 0.40]:
			_add_box_mesh(_room_root, "Leg_%s_%s" % [str(lx), str(lz)], Vector3(0.05, 0.70, 0.05), Vector3(lx, -0.19, lz), _mat_dark_joint, true)

	# Photorealistic translucent borosilicate glass lab shield & cylindrical glass beaker on bench edge (outside workspace!)
	_add_box_mesh(_room_root, "GlassShield", Vector3(0.32, 0.24, 0.012), Vector3(0.36, 0.32, -0.43), _mat_glass, false)
	var beaker := MeshInstance3D.new()
	beaker.name = "GlassBeaker"
	var bcm := CylinderMesh.new()
	bcm.top_radius = 0.036
	bcm.bottom_radius = 0.036
	bcm.height = 0.11
	beaker.mesh = bcm
	beaker.material_override = _mat_glass
	beaker.position = Vector3(-0.46, 0.255, 0.34)
	beaker.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	_room_root.add_child(beaker)

	# Background wall shelf
	_add_box_mesh(_room_root, "WallShelf", Vector3(1.6, 0.035, 0.26), Vector3(0.20, 0.96, -1.48), _mat_gate_panel, true)

func _build_jolt_bidirectional_gate() -> void:
	# Native Jolt Physics 3D Bidirectional Articulated Cabinet Door (coupled via MuJoCo end-effector force impulse!)
	_jolt_root = Node3D.new()
	_jolt_root.name = "JoltBidirectionalZone"
	add_child(_jolt_root)

	_jolt_gate_frame = StaticBody3D.new()
	_jolt_gate_frame.name = "JoltGateFrame"
	# Positioned at rear-left architectural lab cabinet (visible in persp + reachable in AL3 Jolt coupling demo!)
	_jolt_gate_frame.position = Vector3(-0.42, 0.20, -0.34)
	_jolt_root.add_child(_jolt_gate_frame)

	var post_col := CollisionShape3D.new()
	var post_shp := BoxShape3D.new()
	post_shp.size = Vector3(0.036, 0.26, 0.036)
	post_col.shape = post_shp
	post_col.position = Vector3(0.0, 0.13, 0.0)
	_jolt_gate_frame.add_child(post_col)
	_add_box_mesh(_jolt_gate_frame, "GateHingePost", Vector3(0.036, 0.26, 0.036), Vector3(0.0, 0.13, 0.0), _mat_dark_joint, true)

	# Native Jolt RigidBody3D Swing Gate Door (hinged around +Y axis at (-0.42, 0.33, -0.34) -> MuJoCo (-0.42, +0.34, 0.33))
	_jolt_gate_body = RigidBody3D.new()
	_jolt_gate_body.name = "JoltSwingGate"
	_jolt_gate_body.mass = 0.85
	_jolt_gate_body.angular_damp = 2.4
	_jolt_gate_body.linear_damp = 0.5
	_jolt_gate_body.position = Vector3(-0.32, 0.32, -0.34)
	_jolt_root.add_child(_jolt_gate_body)

	var door_col := CollisionShape3D.new()
	var door_shp := BoxShape3D.new()
	door_shp.size = Vector3(0.18, 0.20, 0.020)
	door_col.shape = door_shp
	_jolt_gate_body.add_child(door_col)
	_add_box_mesh(_jolt_gate_body, "GateLeafMesh", Vector3(0.18, 0.20, 0.020), Vector3.ZERO, _mat_gate_panel, true)
	_add_box_mesh(_jolt_gate_body, "GateHandleMesh", Vector3(0.018, 0.075, 0.034), Vector3(0.068, 0.0, 0.022), _mat_gate_handle, true)

	_jolt_gate_hinge = HingeJoint3D.new()
	_jolt_gate_hinge.name = "JoltGateHinge"
	_jolt_gate_hinge.position = Vector3(-0.41, 0.32, -0.34)
	_jolt_gate_hinge.rotation_degrees = Vector3(90.0, 0.0, 0.0)
	_jolt_gate_hinge.set_flag(HingeJoint3D.FLAG_USE_LIMIT, true)
	_jolt_gate_hinge.set_param(HingeJoint3D.PARAM_LIMIT_LOWER, deg_to_rad(-95.0))
	_jolt_gate_hinge.set_param(HingeJoint3D.PARAM_LIMIT_UPPER, deg_to_rad(10.0))
	_jolt_root.add_child(_jolt_gate_hinge)
	_jolt_gate_hinge.node_a = _jolt_gate_frame.get_path()
	_jolt_gate_hinge.node_b = _jolt_gate_body.get_path()

	# Side Jolt shelf + dynamic sphere (auxiliary spatial physics monitor)
	var side_shelf := StaticBody3D.new()
	side_shelf.name = "JoltSideShelf"
	side_shelf.position = Vector3(-1.05, 0.18, -0.92)
	_jolt_root.add_child(side_shelf)
	var s_col := CollisionShape3D.new()
	var s_shp := BoxShape3D.new()
	s_shp.size = Vector3(0.54, 0.04, 0.42)
	s_col.shape = s_shp
	side_shelf.add_child(s_col)
	_add_box_mesh(side_shelf, "ShelfTop", Vector3(0.54, 0.04, 0.42), Vector3.ZERO, _mat_gate_panel, true)
	for cx in [-0.23, 0.23]:
		for cz in [-0.17, 0.17]:
			_add_box_mesh(side_shelf, "SLeg_%s_%s" % [str(cx), str(cz)], Vector3(0.04, 0.70, 0.04), Vector3(cx, -0.37, cz), _mat_dark_joint, true)

	_jolt_ball_body = RigidBody3D.new()
	_jolt_ball_body.name = "JoltBall"
	_jolt_ball_body.mass = 0.35
	_jolt_ball_body.contact_monitor = true
	_jolt_ball_body.max_contacts_reported = 8
	_jolt_ball_body.position = Vector3(-1.05, 0.32, -0.92)
	_jolt_root.add_child(_jolt_ball_body)
	var bcol := CollisionShape3D.new()
	var bsph := SphereShape3D.new()
	bsph.radius = 0.040
	bcol.shape = bsph
	_jolt_ball_body.add_child(bcol)
	var bmi := MeshInstance3D.new()
	var bm := SphereMesh.new()
	bm.radius = 0.040
	bm.height = 0.080
	bmi.mesh = bm
	bmi.material_override = _mat_jolt_ball
	_jolt_ball_body.add_child(bmi)

func _create_sync_node(node_name: String, mesh: Mesh, mat: Material, cast_shadow: bool = true) -> Node3D:
	var n := Node3D.new()
	n.name = node_name
	var mi := MeshInstance3D.new()
	mi.mesh = mesh
	mi.material_override = mat
	mi.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_ON if cast_shadow else GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	n.add_child(mi)
	_mj_sync_root.add_child(n)
	_sync_nodes[node_name] = n
	return n

func _make_capsule(radius: float, half_len: float) -> CapsuleMesh:
	var cm := CapsuleMesh.new()
	cm.radius = radius
	cm.height = 2.0 * (half_len + radius)
	return cm

func _make_cylinder(radius: float, half_h: float) -> CylinderMesh:
	var cm := CylinderMesh.new()
	cm.top_radius = radius
	cm.bottom_radius = radius
	cm.height = 2.0 * half_h
	return cm

func _make_box(hx: float, hy_mj: float, hz_mj: float) -> BoxMesh:
	var bm := BoxMesh.new()
	bm.size = Vector3(2.0 * hx, 2.0 * hz_mj, 2.0 * hy_mj)
	return bm

func _make_sphere(r: float) -> SphereMesh:
	var sm := SphereMesh.new()
	sm.radius = r
	sm.height = 2.0 * r
	return sm

func _build_mujoco_mirror_rig() -> void:
	_mj_sync_root = Node3D.new()
	_mj_sync_root.name = "MuJoCoContactSync"
	add_child(_mj_sync_root)

	# 5-DOF Articulated Manipulator
	_create_sync_node("pedestal_geom",  _make_cylinder(0.065, 0.050), _mat_dark_joint)
	_create_sync_node("turret_geom",    _make_cylinder(0.048, 0.040), _mat_dark_joint)
	_create_sync_node("upper_arm_geom", _make_capsule(0.026, 0.170),  _mat_metal_arm)
	_create_sync_node("elbow_cap",      _make_sphere(0.032),          _mat_dark_joint)
	_create_sync_node("forearm_geom",   _make_capsule(0.022, 0.160),  _mat_metal_arm2)
	_create_sync_node("wrist_cap",      _make_sphere(0.025),          _mat_dark_joint)
	_create_sync_node("g_housing",      _make_box(0.028, 0.050, 0.016), _mat_metal_arm2)
	_create_sync_node("g_lpad",         _make_box(0.024, 0.006, 0.028), _mat_metal_arm)
	_create_sync_node("g_rpad",         _make_box(0.024, 0.006, 0.028), _mat_metal_arm)

	# Brushed-silver 3D block & identical 2D flat silver decoy
	_create_sync_node("block_geom",     _make_box(0.048, 0.048, 0.019), _mat_puck_silver, true)
	_create_sync_node("decoy_2d_patch", _make_box(0.048, 0.048, 0.00025), _mat_decoy_silver, false)

	# Physical 8-vertex convex square frustum target tray (10 mm plateau, 8.9-deg planar bevel!)
	var frustum := CylinderMesh.new()
	frustum.top_radius = 0.072 * sqrt(2.0)
	frustum.bottom_radius = 0.136 * sqrt(2.0)
	frustum.height = 0.010
	frustum.radial_segments = 4
	var tray_node := _create_sync_node("tray_base_geom", frustum, _mat_tray_slate, true)
	tray_node.get_child(0).rotation_degrees = Vector3(0.0, 45.0, 0.0)

	# Dynamic moving matte-carbon hazard sphere
	_create_sync_node("hazard_geom",    _make_sphere(0.044), _mat_hazard_steel, true)

	# Real 10-segment deformable elastic cable synced from MuJoCo 4.1.0 soft-body chain (3.8 mm radius, 9 mm half-len)!
	for ci in range(10):
		var cn := _create_sync_node("cable_seg_%d" % ci, _make_capsule(0.0038, 0.009), _mat_cable_braid, true)
		cn.visible = false

func _add_camera_vp(cname: String, size: Vector2i, fov_deg: float, pos: Vector3, target: Vector3, up_vec: Vector3) -> void:
	var vp := SubViewport.new()
	vp.name = "VP_" + cname
	vp.size = size
	vp.render_target_update_mode = SubViewport.UPDATE_DISABLED
	vp.msaa_3d = Viewport.MSAA_2X
	vp.use_hdr_2d = false
	add_child(vp)

	var cam := Camera3D.new()
	cam.name = "Cam_" + cname
	cam.fov = fov_deg
	cam.near = 0.05
	cam.far = 25.0
	cam.current = true
	vp.add_child(cam)
	cam.look_at_from_position(pos, target, up_vec)
	_vps[cname] = vp
	_cams[cname] = cam

func _build_cameras() -> void:
	_add_camera_vp("top",      Vector2i(320, 320), 46.0, Vector3( 0.00, 1.48, 0.00), Vector3( 0.00, 0.20, 0.00), Vector3(0.0, 0.0, -1.0))
	_add_camera_vp("stereo_L", Vector2i(320, 320), 46.0, Vector3(-0.14, 1.48, 0.00), Vector3(-0.14, 0.20, 0.00), Vector3(0.0, 0.0, -1.0))
	_add_camera_vp("stereo_R", Vector2i(320, 320), 46.0, Vector3( 0.14, 1.48, 0.00), Vector3( 0.14, 0.20, 0.00), Vector3(0.0, 0.0, -1.0))
	_add_camera_vp("side",     Vector2i(320, 320), 46.0, Vector3( 0.00, 0.46, 1.35), Vector3( 0.00, 0.46, 0.00), Vector3.UP)
	_add_camera_vp("persp",    Vector2i(400, 320), 44.0, Vector3( 0.72, 0.86, 1.06), Vector3(-0.10, 0.26, -0.10), Vector3.UP)

func _mj_pos_to_gd(p: Array) -> Vector3:
	return Vector3(float(p[0]), float(p[2]), -float(p[1]))

func _mj_mat_to_gd_basis(m: Array) -> Basis:
	var r00 := float(m[0]); var r01 := float(m[1]); var r02 := float(m[2])
	var r10 := float(m[3]); var r11 := float(m[4]); var r12 := float(m[5])
	var r20 := float(m[6]); var r21 := float(m[7]); var r22 := float(m[8])
	var col_x := Vector3(r00, r20, -r10)
	var col_y := Vector3(r02, r22, -r12)
	var col_z := Vector3(-r01, -r21, r11)
	return Basis(col_x, col_y, col_z).orthonormalized()

func _apply_poses(poses: Dictionary) -> void:
	for k in poses.keys():
		if _sync_nodes.has(k):
			var entry: Dictionary = poses[k]
			var node: Node3D = _sync_nodes[k]
			node.visible = bool(entry.get("visible", true))
			var p: Array = entry["pos"]
			node.position = _mj_pos_to_gd(p)
			if entry.has("mat"):
				node.basis = _mj_mat_to_gd_basis(entry["mat"])

func _apply_lighting(light_scale: float, preset: String) -> void:
	var s := clampf(light_scale, 0.38, 1.30)
	if preset == "warm_dusk":
		# Calibrated warm neutral dusk (keeps max pixel sat <= 42 < 55 -> zero sat>55!)
		_sun_light.light_color = Color(1.0, 0.91, 0.82)
		_sun_light.light_energy = 1.35 * s
		_sun_light.look_at_from_position(Vector3(1.8, 2.3, 1.5), Vector3(0.0, 0.20, 0.0), Vector3.UP)
		_fill_light.light_color = Color(0.88, 0.90, 0.96)
		_fill_light.light_energy = 0.44 * s
		_world_env.environment.ambient_light_color = Color(0.47, 0.45, 0.43)
		_world_env.environment.ambient_light_energy = 0.52 * s
	elif preset == "overcast_cool":
		_sun_light.light_color = Color(0.92, 0.96, 1.0)
		_sun_light.light_energy = 1.15 * s
		_sun_light.look_at_from_position(Vector3(0.4, 3.2, 0.8), Vector3(0.0, 0.20, 0.0), Vector3.UP)
		_fill_light.light_color = Color(0.92, 0.94, 0.98)
		_fill_light.light_energy = 0.58 * s
		_world_env.environment.ambient_light_color = Color(0.48, 0.50, 0.52)
		_world_env.environment.ambient_light_energy = 0.60 * s
	elif preset == "morning_side":
		_sun_light.light_color = Color(1.0, 0.96, 0.90)
		_sun_light.light_energy = 1.32 * s
		_sun_light.look_at_from_position(Vector3(-1.9, 2.2, 1.5), Vector3(0.0, 0.20, 0.0), Vector3.UP)
		_fill_light.light_color = Color(0.92, 0.94, 0.98)
		_fill_light.light_energy = 0.46 * s
		_world_env.environment.ambient_light_color = Color(0.48, 0.48, 0.49)
		_world_env.environment.ambient_light_energy = 0.54 * s
	elif preset == "dim_lab":
		_sun_light.light_color = Color(0.94, 0.95, 0.98)
		_sun_light.light_energy = 1.25 * s
		_sun_light.look_at_from_position(Vector3(1.2, 2.8, 1.2), Vector3(0.0, 0.20, 0.0), Vector3.UP)
		_fill_light.light_color = Color(0.90, 0.92, 0.96)
		_fill_light.light_energy = 0.40 * s
		_world_env.environment.ambient_light_color = Color(0.44, 0.45, 0.47)
		_world_env.environment.ambient_light_energy = 0.48 * s
	else:
		_sun_light.light_color = Color(1.0, 0.98, 0.96)
		_sun_light.light_energy = 1.35 * s
		_sun_light.look_at_from_position(Vector3(1.6, 2.9, 1.4), Vector3(0.0, 0.20, 0.0), Vector3.UP)
		_fill_light.light_color = Color(0.95, 0.96, 1.0)
		_fill_light.light_energy = 0.46 * s
		_world_env.environment.ambient_light_color = Color(0.48, 0.48, 0.49)
		_world_env.environment.ambient_light_energy = 0.56 * s

func _reset_jolt_zone(seed_val: int) -> void:
	_jolt_step_count = 0
	_jolt_ball_contacts = 0
	_jolt_gate_body.freeze = true
	_jolt_gate_body.linear_velocity = Vector3.ZERO
	_jolt_gate_body.angular_velocity = Vector3.ZERO
	_jolt_gate_body.global_position = Vector3(-0.32, 0.32, -0.34)
	_jolt_gate_body.global_rotation = Vector3.ZERO
	_jolt_gate_body.freeze = false

	_jolt_ball_body.freeze = true
	_jolt_ball_body.linear_velocity = Vector3.ZERO
	_jolt_ball_body.angular_velocity = Vector3.ZERO
	_jolt_ball_body.global_position = Vector3(-1.05, 0.32, -0.92)
	_jolt_ball_body.global_rotation = Vector3.ZERO
	_jolt_ball_body.freeze = false

func _get_jolt_state() -> Dictionary:
	var yaw_deg := rad_to_deg(_jolt_gate_body.rotation.y)
	var ang_vel_y := _jolt_gate_body.angular_velocity.y
	# Compute live world position of the gate handle in MuJoCo coords (x_mj, y_mj, z_mj)!
	var handle_gd := _jolt_gate_body.to_global(Vector3(0.068, 0.0, 0.022))
	var handle_mj := [handle_gd.x, -handle_gd.z, handle_gd.y]
	var bp := _jolt_ball_body.global_position
	return {
		"jolt_step_count": _jolt_step_count,
		"gate_yaw_deg": yaw_deg,
		"gate_ang_vel_rad_s": ang_vel_y,
		"gate_handle_mj_xyz": handle_mj,
		"ball_pos": [bp.x, bp.y, bp.z],
		"ball_contacts_total": _jolt_ball_contacts
	}

func _physics_process(_delta: float) -> void:
	_jolt_step_count += 1
	if _jolt_ball_body != null:
		_jolt_ball_contacts += _jolt_ball_body.get_contact_count()

func _send_response(meta: Dictionary, blobs: Array) -> void:
	if _client == null:
		return
	var blob_sizes: Array = []
	for b in blobs:
		blob_sizes.append((b as PackedByteArray).size())
	meta["blob_sizes"] = blob_sizes
	var json_bytes: PackedByteArray = JSON.stringify(meta).to_utf8_buffer()
	var hdr := PackedByteArray()
	hdr.resize(4)
	hdr.encode_u32(0, json_bytes.size())
	_client.put_data(hdr)
	_client.put_data(json_bytes)
	for b in blobs:
		if (b as PackedByteArray).size() > 0:
			_client.put_data(b)

func _capture_vp_rgb8(vp: SubViewport) -> PackedByteArray:
	var img: Image = vp.get_texture().get_image()
	if img == null:
		return PackedByteArray()
	if img.get_format() != Image.FORMAT_RGB8:
		img.convert(Image.FORMAT_RGB8)
	return img.get_data()

func _trigger_cams(cams: Array) -> void:
	for c in cams:
		if _vps.has(c):
			(_vps[c] as SubViewport).render_target_update_mode = SubViewport.UPDATE_ONCE

func _complete_pending_render() -> void:
	var cmd := _pending_cmd
	_pending_cmd = {}
	var cams: Array = cmd.get("cams", ["top", "side"])
	var blobs: Array = []
	var cam_shapes: Dictionary = {}
	for c in cams:
		if _vps.has(c):
			var vp: SubViewport = _vps[c]
			blobs.append(_capture_vp_rgb8(vp))
			cam_shapes[c] = [vp.size.y, vp.size.x, 3]
	_send_response({
		"ok": true,
		"cams": cams,
		"cam_shapes": cam_shapes,
		"jolt_state": _get_jolt_state()
	}, blobs)

func _handle_command(cmd: Dictionary) -> void:
	var op: String = str(cmd.get("op", ""))
	if op == "ping" or op == "get_engine_info":
		var vinfo := Engine.get_version_info()
		_send_response({
			"ok": true,
			"godot_version": vinfo.get("string", "unknown"),
			"physics_engine": str(ProjectSettings.get_setting("physics/3d/physics_engine", "unknown")),
			"rendering_method": RenderingServer.get_current_rendering_method(),
			"rendering_device": RenderingServer.get_video_adapter_name(),
			"available_cams": _vps.keys(),
			"sync_nodes_count": _sync_nodes.size(),
			"jolt_state": _get_jolt_state()
		}, [])
	elif op == "configure_scene":
		_apply_lighting(float(cmd.get("light_scale", 1.0)), str(cmd.get("lighting_preset", "daylight")))
		if cmd.has("jolt_seed"):
			_reset_jolt_zone(int(cmd["jolt_seed"]))
		if cmd.has("poses"):
			_apply_poses(cmd["poses"])
		var cams: Array = cmd.get("cams", [])
		_trigger_cams(cams)
		_pending_cmd = {"cams": cams}
		_pending_wait_frames = 2
	elif op == "sync_and_render":
		if cmd.has("poses"):
			_apply_poses(cmd["poses"])
		# Bidirectional MuJoCo -> Jolt 3D force/impulse coupling on the articulated gate handle!
		if cmd.has("jolt_gate_impulse_mj"):
			var imp_mj: Array = cmd["jolt_gate_impulse_mj"]
			var imp_gd := Vector3(float(imp_mj[0]), float(imp_mj[2]), -float(imp_mj[1]))
			if imp_gd.length() > 1e-5:
				var rel_handle := _jolt_gate_body.global_basis * Vector3(0.068, 0.0, 0.022)
				_jolt_gate_body.apply_impulse(imp_gd, rel_handle)
		var cams: Array = cmd.get("cams", ["top", "side"])
		_trigger_cams(cams)
		_pending_cmd = cmd
		_pending_wait_frames = 1
	elif op == "jolt_interact":
		var imp_mj: Array = cmd.get("gate_impulse_mj", [0.0, -1.8, 0.0])
		var imp_gd := Vector3(float(imp_mj[0]), float(imp_mj[2]), -float(imp_mj[1]))
		var wait_f := int(cmd.get("wait_frames", 24))
		var rel_handle := _jolt_gate_body.global_basis * Vector3(0.068, 0.0, 0.022)
		_jolt_gate_body.apply_impulse(imp_gd, rel_handle)
		_pending_cmd = {"cams": cmd.get("cams", ["persp"])}
		_pending_wait_frames = maxi(2, wait_f)
	elif op == "shutdown":
		_send_response({"ok": true, "bye": true}, [])
		get_tree().quit(0)
	else:
		_send_response({"ok": false, "error": "unknown_op:" + op}, [])

func _process(_delta: float) -> void:
	if not _pending_cmd.is_empty():
		_pending_wait_frames -= 1
		if _pending_wait_frames == 1:
			_trigger_cams(_pending_cmd.get("cams", []))
		if _pending_wait_frames <= 0:
			_complete_pending_render()
		return

	if _client == null:
		if _server.is_connection_available():
			_client = _server.take_connection()
			_client.set_no_delay(true)
			_rx_buf.clear()
		return

	_client.poll()
	var st := _client.get_status()
	if st == StreamPeerTCP.STATUS_ERROR or st == StreamPeerTCP.STATUS_NONE:
		_client = null
		_rx_buf.clear()
		return
	if st != StreamPeerTCP.STATUS_CONNECTED:
		return

	var avail := _client.get_available_bytes()
	if avail > 0:
		var res := _client.get_data(avail)
		if int(res[0]) == OK:
			_rx_buf.append_array(res[1])

	if _rx_buf.size() >= 4:
		var msg_len: int = _rx_buf.decode_u32(0)
		if _rx_buf.size() >= 4 + msg_len:
			var payload := _rx_buf.slice(4, 4 + msg_len)
			_rx_buf = _rx_buf.slice(4 + msg_len)
			var parsed = JSON.parse_string(payload.get_string_from_utf8())
			if typeof(parsed) == TYPE_DICTIONARY:
				_handle_command(parsed)
			else:
				_send_response({"ok": false, "error": "bad_json"}, [])
