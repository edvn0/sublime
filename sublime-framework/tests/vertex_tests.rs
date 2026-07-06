use glam::Mat4;
use sublime_framework::InstanceData;

#[test]
fn instance_data_keeps_top_three_rows_of_each_column() {
    let model = Mat4::from_translation(glam::Vec3::new(1.0, 2.0, 3.0));
    let cols = model.to_cols_array_2d();

    let instance = InstanceData::from_model(model, 0);

    for (i, col) in cols.iter().enumerate() {
        assert_eq!(instance.columns[i], [col[0], col[1], col[2]]);
    }
}

#[test]
fn instance_data_carries_material_index() {
    let instance = InstanceData::from_model(Mat4::IDENTITY, 7);

    assert_eq!(instance.material_index, 7);
}

#[test]
fn instance_data_is_twelve_floats_plus_a_material_index() {
    assert_eq!(
        std::mem::size_of::<InstanceData>(),
        12 * std::mem::size_of::<f32>() + std::mem::size_of::<u32>()
    );
}

#[test]
#[should_panic]
fn instance_data_from_model_rejects_non_affine_matrix() {
    let mut model = Mat4::IDENTITY;
    model.w_axis.w = 2.0;

    let _ = InstanceData::from_model(model, 0);
}
