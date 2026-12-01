package com.fgt.galleryfl.data.local

import androidx.room.Dao
import androidx.room.Insert
import androidx.room.OnConflictStrategy
import androidx.room.Query

@Dao
interface PhotoIndexDao {
    @Query("SELECT * FROM photo_index")
    suspend fun getAll(): List<PhotoIndexEntity>

    @Insert(onConflict = OnConflictStrategy.REPLACE)
    suspend fun upsertAll(rows: List<PhotoIndexEntity>)
}
